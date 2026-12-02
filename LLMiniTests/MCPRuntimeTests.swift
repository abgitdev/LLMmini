import XCTest
import Darwin
import CryptoKit
import MLXLMCommon
import enum Tokenizers.ChatTemplateRenderer
import ImageIO
@testable import LLMini

final class MCPRuntimeTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    override func setUpWithError() throws {
        try super.setUpWithError()
        ProcessLifecycleEvidence.snapshot(name: name, phase: "before")
    }
    override func tearDown() async throws {
        await ProcessLifecycleEvidence.idle(name: name)
        try await super.tearDown()
    }

    /// Cancellation stays pending until release; the joined policy operation
    /// must reject it rather than obtaining a snapshot or revalidation lease.
    private actor ExecutableCancellationGate {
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

    actor FakeTransport: MCPTransport {
        let listedToolCount: Int
        var notifications: [String] = []
        var calls: [String] = []
        var callParameters: [JSONValue] = []

        init(listedToolCount: Int = 1) {
            self.listedToolCount = listedToolCount
        }

        func request(method: String, params: JSONValue?) async throws -> JSONValue {
            calls.append(method)
            if method == "tools/call", let params { callParameters.append(params) }
            switch method {
            case "initialize":
                return .object([
                    "protocolVersion": .string(MCPClient.protocolVersion),
                    "capabilities": .object(["tools": .object([:])]),
                    "serverInfo": .object(["name": .string("fake")]),
                ])
            case "tools/list":
                return .object([
                    "tools": .array((0..<listedToolCount).map { index in
                        .object([
                            "name": .string(
                                listedToolCount == 1 ? "echo" : "tool_\(index)"
                            ),
                            "description": .string("Echo one value"),
                            "inputSchema": .object([
                                "type": .string("object"),
                                "properties": .object([
                                    "value": .object([
                                        "type": .string("string"),
                                    ]),
                                ]),
                                "required": .array([.string("value")]),
                            ]),
                        ])
                    }),
                ])
            case "tools/call":
                return .object([
                    "content": .array([
                        .object([
                            "type": .string("text"),
                            "text": .string("echoed"),
                        ]),
                    ]),
                    "isError": .bool(false),
                ])
            default:
                throw MCPRuntimeError.protocolError("unexpected method")
            }
        }

        func notify(method: String, params: JSONValue?) async throws {
            notifications.append(method)
        }

        func close() async {}
    }

    actor PagedTransport: MCPTransport {
        let pages: [JSONValue]
        private(set) var requestCount = 0

        init(pages: [JSONValue]) {
            self.pages = pages
        }

        func request(method: String, params: JSONValue?) async throws -> JSONValue {
            guard method == "tools/list", requestCount < pages.count else {
                throw MCPRuntimeError.protocolError("unexpected page request")
            }
            defer { requestCount += 1 }
            return pages[requestCount]
        }

        func notify(method: String, params: JSONValue?) async throws {}
        func close() async {}
    }

    /// Deliberately ignores task cancellation while a request is blocked,
    /// like the stdio availableData worker. Only close releases the request.
    actor BlockingTransport: MCPTransport {
        let started: XCTestExpectation
        private var continuation: CheckedContinuation<JSONValue, any Error>?
        private var isClosed = false
        private(set) var closeCount = 0
        private(set) var requestExited = false

        init(started: XCTestExpectation) {
            self.started = started
        }

        func request(method: String, params: JSONValue?) async throws -> JSONValue {
            defer { requestExited = true }
            guard !isClosed else {
                throw MCPRuntimeError.serverUnavailable("closed")
            }
            return try await withCheckedThrowingContinuation { continuation in
                self.continuation = continuation
                started.fulfill()
            }
        }

        func notify(method: String, params: JSONValue?) async throws {}

        func close() async {
            closeCount += 1
            isClosed = true
            continuation?.resume(throwing: MCPRuntimeError.serverUnavailable("closed"))
            continuation = nil
        }
    }

    func testClientInitializesListsAndCallsTools() async throws {
        let transport = FakeTransport()
        let client = MCPClient(transport: transport)
        try await client.initialize()
        let tools = try await client.listTools()
        let result = try await client.callTool(
            name: "echo",
            arguments: ["value": .string("hello")]
        )

        XCTAssertEqual(tools.map(\.name), ["echo"])
        XCTAssertEqual(result, "echoed")
        let notifications = await transport.notifications
        XCTAssertEqual(notifications, ["notifications/initialized"])
        let calls = await transport.calls
        XCTAssertEqual(calls, ["initialize", "tools/list", "tools/call"])
    }

    func testClientToolLimitAcceptsExactBoundaryAndRejectsOverflow() async throws {
        let exactClient = MCPClient(transport: FakeTransport(
            listedToolCount: MCPToolExposurePolicy.maximumToolsPerServer
        ))
        let exact = try await exactClient.listTools()
        XCTAssertEqual(
            exact.count,
            MCPToolExposurePolicy.maximumToolsPerServer
        )

        let overflowClient = MCPClient(transport: FakeTransport(
            listedToolCount: MCPToolExposurePolicy.maximumToolsPerServer + 1
        ))
        do {
            _ = try await overflowClient.listTools()
            XCTFail("A server must not exceed its exposed-tool limit")
        } catch {
            XCTAssertEqual(
                error as? MCPRuntimeError,
                .protocolError("MCP tool exposure limit exceeded")
            )
        }
    }

    func testCancelledRequestClosesAndJoinsBlockedTransport() async throws {
        let started = expectation(description: "request started")
        let completed = expectation(description: "cancelled request joined")
        let transport = BlockingTransport(started: started)
        let client = MCPClient(transport: transport)
        let request = Task { try await client.listTools() }
        await fulfillment(of: [started], timeout: 2)
        let observer = Task { () -> Bool in
            defer { completed.fulfill() }
            do {
                _ = try await request.value
                return false
            } catch {
                return error is CancellationError
            }
        }
        request.cancel()
        await fulfillment(of: [completed], timeout: 2)
        let closeCount = await transport.closeCount
        let requestExited = await transport.requestExited
        XCTAssertGreaterThan(closeCount, 0)
        XCTAssertTrue(requestExited)
        // Also makes a failing regression test release its blocked fixture.
        await transport.close()
        let wasCancelled = await observer.value
        XCTAssertTrue(wasCancelled)
    }

    func testTimedOutRequestClosesAndJoinsBlockedTransport() async throws {
        let started = expectation(description: "timeout request started")
        let completed = expectation(description: "timed-out request joined")
        let transport = BlockingTransport(started: started)
        let client = MCPClient(
            transport: transport,
            requestTimeout: .milliseconds(25)
        )
        let observer = Task { () -> MCPRuntimeError? in
            defer { completed.fulfill() }
            do {
                _ = try await client.listTools()
                return nil
            } catch {
                return error as? MCPRuntimeError
            }
        }
        await fulfillment(of: [started, completed], timeout: 2)
        let closeCount = await transport.closeCount
        let requestExited = await transport.requestExited
        XCTAssertGreaterThan(closeCount, 0)
        XCTAssertTrue(requestExited)
        await transport.close()
        let failure = await observer.value
        XCTAssertEqual(failure, .timedOut)
    }

    func testToolPaginationAcceptsExactPageBoundaryAndRejectsOverflow() async throws {
        let maximumPages = MCPToolExposurePolicy.maximumToolListPages
        let exactTransport = PagedTransport(pages: (0..<maximumPages).map { index in
            toolPage(
                [wireDescriptor(name: "tool_\(index)")],
                nextCursor: index + 1 < maximumPages ? "page_\(index + 1)" : nil
            )
        })
        let exact = try await MCPClient(transport: exactTransport).listTools()
        XCTAssertEqual(exact.count, maximumPages)
        let exactRequests = await exactTransport.requestCount
        XCTAssertEqual(exactRequests, maximumPages)

        let overflowTransport = PagedTransport(pages: (0...maximumPages).map { index in
            toolPage(
                [wireDescriptor(name: "tool_\(index)")],
                nextCursor: "page_\(index + 1)"
            )
        })
        do {
            _ = try await MCPClient(transport: overflowTransport).listTools(
                maximumCount: MCPToolExposurePolicy.maximumExposedTools
            )
            XCTFail("Pagination must stop at its page budget")
        } catch {
            XCTAssertEqual(
                error as? MCPRuntimeError,
                .protocolError("MCP tool pagination limit exceeded")
            )
        }
        let overflowRequests = await overflowTransport.requestCount
        XCTAssertEqual(overflowRequests, maximumPages)
    }

    func testToolPaginationRejectsRepeatedCursorAndNoProgress() async throws {
        let repeated = MCPClient(transport: PagedTransport(pages: [
            toolPage([wireDescriptor(name: "first")], nextCursor: "again"),
            toolPage([wireDescriptor(name: "second")], nextCursor: "again"),
        ]))
        do {
            _ = try await repeated.listTools()
            XCTFail("A repeated cursor must be rejected")
        } catch {
            XCTAssertEqual(
                error as? MCPRuntimeError,
                .protocolError("MCP tool pagination cursor repeated")
            )
        }
        let noProgress = MCPClient(transport: PagedTransport(pages: [
            toolPage([], nextCursor: "more"),
        ]))
        do {
            _ = try await noProgress.listTools()
            XCTFail("A nonterminal empty page must be rejected")
        } catch {
            XCTAssertEqual(
                error as? MCPRuntimeError,
                .protocolError("MCP tool pagination made no progress")
            )
        }
    }

    func testToolDiscoveryByteBudgetIsCumulativeAndExact() async throws {
        let descriptors = [
            wireDescriptor(name: "first", description: "first description"),
            wireDescriptor(name: "second", description: "second description"),
        ]
        let pages = [
            toolPage([descriptors[0]], nextCursor: "second"),
            toolPage([descriptors[1]]),
        ]
        let exactBytes = try descriptors.reduce(0) { total, descriptor in
            total + (try JSONSerialization.data(
                withJSONObject: descriptor.anyValue,
                options: [.sortedKeys]
            )).count
        }
        let exact = try await MCPClient(
            transport: PagedTransport(pages: pages)
        ).listTools(maximumDescriptorBytes: exactBytes)
        XCTAssertEqual(exact.count, 2)
        do {
            _ = try await MCPClient(
                transport: PagedTransport(pages: pages)
            ).listTools(maximumDescriptorBytes: exactBytes - 1)
            XCTFail("One byte beyond the cumulative discovery budget must fail")
        } catch {
            XCTAssertEqual(
                error as? MCPRuntimeError,
                .protocolError("MCP tool discovery byte limit exceeded")
            )
        }
    }

    func testAggregateToolLimitReservesManifestCapacityAndRejectsOverflow() throws {
        XCTAssertEqual(
            MCPToolExposurePolicy.maximumExposedTools
                + MCPToolExposurePolicy.reservedNonMCPDefinitions,
            AgentRuntime.ToolCapabilityManifest.maximumDefinitions
        )
        var routes: [String: MCPToolProvider.Route] = [:]
        for serverIndex in 0..<3 {
            let client = MCPClient(transport: FakeTransport())
            try MCPToolProvider.registerRoutes(
                toolDescriptors(
                    count: MCPToolExposurePolicy.maximumToolsPerServer
                ),
                serverName: "server_\(serverIndex)",
                client: client,
                routes: &routes
            )
        }
        XCTAssertEqual(
            routes.count,
            MCPToolExposurePolicy.maximumExposedTools
        )

        XCTAssertThrowsError(try MCPToolProvider.registerRoutes(
            toolDescriptors(count: 1),
            serverName: "overflow",
            client: MCPClient(transport: FakeTransport()),
            routes: &routes
        )) { error in
            XCTAssertEqual(
                error as? MCPRuntimeError,
                .protocolError("MCP tool exposure limit exceeded")
            )
        }
        XCTAssertEqual(
            routes.count,
            MCPToolExposurePolicy.maximumExposedTools
        )
    }

    func testExposureByteBudgetsAcceptExactBoundaryAndRejectOverflowAtomically() throws {
        XCTAssertEqual(
            MCPToolExposurePolicy.maximumExposedSchemaBytes
                + MCPToolExposurePolicy.reservedNonMCPSchemaBytes,
            AgentRuntime.ToolCapabilityManifest.maximumVisibleSchemaBytes
        )
        XCTAssertEqual(
            MCPToolExposurePolicy.maximumExposedCanonicalBytes
                + MCPToolExposurePolicy.reservedNonMCPCanonicalBytes,
            AgentRuntime.ToolCapabilityManifest.maximumCanonicalBytes
        )
        var exact = MCPToolExposureBudget()
        try exact.reserve(specBytes: 17, definitionBytes: 31)
        try exact.reserve(
            specBytes: MCPToolExposurePolicy.maximumExposedSchemaBytes - 2 - 17 - 1,
            definitionBytes: MCPToolExposurePolicy.maximumExposedCanonicalBytes - 31
        )
        XCTAssertEqual(exact.count, 2)
        XCTAssertEqual(exact.schemaBytes, MCPToolExposurePolicy.maximumExposedSchemaBytes)
        XCTAssertEqual(exact.canonicalBytes, MCPToolExposurePolicy.maximumExposedCanonicalBytes)

        var schemaOverflow = MCPToolExposureBudget()
        XCTAssertThrowsError(try schemaOverflow.reserve(
            specBytes: MCPToolExposurePolicy.maximumExposedSchemaBytes - 1,
            definitionBytes: 0
        )) { error in
            XCTAssertEqual(
                error as? MCPRuntimeError,
                .protocolError("MCP tool schema exposure limit exceeded")
            )
        }
        XCTAssertEqual(schemaOverflow.count, 0)
        XCTAssertEqual(schemaOverflow.schemaBytes, 2)

        var canonicalOverflow = MCPToolExposureBudget()
        XCTAssertThrowsError(try canonicalOverflow.reserve(
            specBytes: 0,
            definitionBytes: MCPToolExposurePolicy.maximumExposedCanonicalBytes + 1
        )) { error in
            XCTAssertEqual(
                error as? MCPRuntimeError,
                .protocolError("MCP tool canonical exposure limit exceeded")
            )
        }
        XCTAssertEqual(canonicalOverflow.count, 0)
        XCTAssertEqual(canonicalOverflow.canonicalBytes, 0)
    }

    func testRouteRegistrationEnforcesCumulativeSchemaBytesBeforePublishing() throws {
        let client = MCPClient(transport: FakeTransport())
        let first = toolDescriptors(count: 1)[0]
        let emptySecond = MCPToolDescriptor(
            name: "second",
            description: "",
            inputSchema: first.inputSchema
        )
        let firstRoute = try MCPToolProvider.makeRoute(
            serverName: "one",
            descriptor: first,
            client: client
        )
        let secondRoute = try MCPToolProvider.makeRoute(
            serverName: "two",
            descriptor: emptySecond,
            client: client
        )
        let firstCost = try MCPToolProvider.exposureCost(for: firstRoute)
        let secondCost = try MCPToolProvider.exposureCost(for: secondRoute)
        let paddingBytes = MCPToolExposurePolicy.maximumExposedSchemaBytes
            - 3 - firstCost.schemaBytes - secondCost.schemaBytes
        XCTAssertGreaterThan(paddingBytes, 0)
        let exactSecond = MCPToolDescriptor(
            name: emptySecond.name,
            description: String(repeating: "x", count: paddingBytes),
            inputSchema: emptySecond.inputSchema
        )
        var exactRoutes: [String: MCPToolProvider.Route] = [:]
        try MCPToolProvider.registerRoutes(
            [first], serverName: "one", client: client, routes: &exactRoutes
        )
        try MCPToolProvider.registerRoutes(
            [exactSecond], serverName: "two", client: client, routes: &exactRoutes
        )
        XCTAssertEqual(exactRoutes.count, 2)

        var overflowRoutes: [String: MCPToolProvider.Route] = [:]
        try MCPToolProvider.registerRoutes(
            [first], serverName: "one", client: client, routes: &overflowRoutes
        )
        let overflowSecond = MCPToolDescriptor(
            name: emptySecond.name,
            description: exactSecond.description + "x",
            inputSchema: emptySecond.inputSchema
        )
        XCTAssertThrowsError(try MCPToolProvider.registerRoutes(
            [overflowSecond], serverName: "two", client: client, routes: &overflowRoutes
        )) { error in
            XCTAssertEqual(
                error as? MCPRuntimeError,
                .protocolError("MCP tool schema exposure limit exceeded")
            )
        }
        XCTAssertEqual(overflowRoutes.count, 1)
        XCTAssertNotNil(overflowRoutes[firstRoute.exposedName])
    }

    func testNamespacedProviderValidatesSchemaAndRequiresApproval() async throws {
        let transport = FakeTransport()
        let client = MCPClient(transport: transport)
        let descriptor = MCPToolDescriptor(
            name: "echo",
            description: "Echo one value",
            inputSchema: .object([
                "type": .string("object"),
                "properties": .object([
                    "value": .object([
                        "type": .string("string"),
                        "enum": .array([.string("allowed")]),
                    ]),
                ]),
                "required": .array([.string("value")]),
            ])
        )
        let route = try MCPToolProvider.makeRoute(
            serverName: "local",
            descriptor: descriptor,
            client: client
        )
        XCTAssertEqual(route.exposedName, "mcp__local__echo")
        XCTAssertThrowsError(try route.definition.validate(.init(
            name: route.exposedName,
            arguments: ["value": .string("not-allowed")]
        )))

        let provider = MCPToolProvider(
            routes: [route.exposedName: route],
            requestApproval: { _, _ in false },
            onEvent: { _, _, _, _ in }
        )
        let denied = try await provider.execute(
            .init(
                name: route.exposedName,
                arguments: ["value": .string("allowed")]
            ),
            context: .init(taskID: UUID())
        )
        XCTAssertEqual(denied.kind, .declined)
        XCTAssertTrue(denied.payload.contains("Denied"))
    }

    func testProjectConfigurationIsWorkspaceBoundAndExecutable() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let server = root.appendingPathComponent("server.command")
        let originalBytes = Data("#!/bin/sh\nexit 0\n".utf8)
        try originalBytes.write(to: server)
        XCTAssertEqual(chmod(server.path, 0o700), 0)
        var originalStatus = stat()
        XCTAssertEqual(Darwin.lstat(server.path, &originalStatus), 0)
        let configDirectory = root.appendingPathComponent(".llmini", isDirectory: true)
        try FileManager.default.createDirectory(
            at: configDirectory,
            withIntermediateDirectories: true
        )
        let config = MCPProjectConfiguration(servers: [
            .init(name: "local", executable: "server.command", arguments: []),
        ])
        try JSONEncoder().encode(config).write(
            to: configDirectory.appendingPathComponent("mcp.json")
        )

        let policy = WorkspacePathPolicy(rootURL: root)
        let validated = try await MCPServerPolicy.load(policy: policy)
        XCTAssertEqual(validated.count, 1)
        XCTAssertEqual(
            validated[0].executableURL.path,
            WorkspaceRootValidator.normalizedURL(server).path
        )
        XCTAssertEqual(validated[0].executableSHA256, sha256(originalBytes))
        try await MCPServerPolicy.revalidate(validated[0], policy: policy)

        let replacementBytes = Data("#!/bin/sh\nexit 1\n".utf8)
        XCTAssertEqual(replacementBytes.count, originalBytes.count)
        try replacementBytes.write(to: server)
        var restoredTimes = [
            originalStatus.st_atimespec,
            originalStatus.st_mtimespec,
        ]
        let restoreResult = server.path.withCString { path in
            restoredTimes.withUnsafeMutableBufferPointer { times in
                Darwin.utimensat(AT_FDCWD, path, times.baseAddress, 0)
            }
        }
        XCTAssertEqual(restoreResult, 0)
        XCTAssertTrue(
            try policy.fileIdentity(at: "server.command")
                .matchesContents(of: validated[0].identity)
        )

        let replacementValidated = try await MCPServerPolicy.load(policy: policy)
        XCTAssertNotEqual(
            replacementValidated[0].executableSHA256,
            validated[0].executableSHA256
        )
        XCTAssertNotEqual(
            try MCPServerPolicy.capabilityBindings(for: replacementValidated),
            try MCPServerPolicy.capabilityBindings(for: validated)
        )
        do {
            try await MCPServerPolicy.revalidate(validated[0], policy: policy)
            XCTFail("Changed executable bytes must fail revalidation")
        } catch let error as MCPRuntimeError {
            guard case .invalidConfiguration = error else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
        XCTAssertNotEqual(
            try policy.fileIdentity(at: "server.command"),
            validated[0].identity,
            "Restoring mtime cannot restore the strict ctime identity"
        )
        do {
            _ = try await MCPServerPolicy.prepareLaunch(validated[0], policy: policy)
            XCTFail("A changed approved executable must not produce a launch lease")
        } catch let error as MCPRuntimeError {
            guard case .invalidConfiguration = error else {
                return XCTFail("Unexpected launch error: \(error)")
            }
        }
    }

    func testPreparedExecutableLeasePinsBytesAndRemovesSnapshotOnRelease() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let original = "#!/bin/sh\nexit 0\n"
        let (policy, server) = try executableFixture(in: root, script: original)
        var lease: MCPExecutableLease? = try await MCPServerPolicy.prepareLaunch(
            server, policy: policy
        )
        let directory = try XCTUnwrap(lease?.directory)
        let snapshotURL = try XCTUnwrap(lease?.executableURL)
        XCTAssertNotEqual(snapshotURL, server.executableURL)
        try Data("#!/bin/sh\nexit 1\n".utf8).write(
            to: server.executableURL,
            options: .atomic
        )
        XCTAssertEqual(try Data(contentsOf: snapshotURL), Data(original.utf8))
        var snapshotStatus = stat()
        XCTAssertEqual(Darwin.lstat(snapshotURL.path, &snapshotStatus), 0)
        XCTAssertEqual(snapshotStatus.st_mode & 0o777, 0o500)
        lease = nil
        XCTAssertFalse(FileManager.default.fileExists(atPath: directory.path))
    }

    func testCancelledExecutableLoadAndRevalidationStopPromptly() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let executable = root.appendingPathComponent("server.command")
        try Data("#!/bin/sh\nexit 0\n".utf8).write(to: executable)
        XCTAssertEqual(chmod(executable.path, 0o700), 0)
        let configDirectory = root.appendingPathComponent(
            ".llmini",
            isDirectory: true
        )
        try FileManager.default.createDirectory(
            at: configDirectory,
            withIntermediateDirectories: true
        )
        try JSONEncoder().encode(MCPProjectConfiguration(servers: [
            .init(name: "local", executable: "server.command"),
        ])).write(to: configDirectory.appendingPathComponent("mcp.json"))
        let policy = WorkspacePathPolicy(rootURL: root)

        let loadReady = expectation(description: "cancelled load is ready")
        let loadGate = ExecutableCancellationGate()
        let loadTask = Task.detached {
            loadReady.fulfill()
            await loadGate.wait()
            return try await MCPServerPolicy.load(policy: policy)
        }
        await fulfillment(of: [loadReady], timeout: 2)
        loadTask.cancel()
        await loadGate.release()
        do {
            _ = try await loadTask.value
            XCTFail("A cancelled executable load must not return a snapshot")
        } catch is CancellationError {
            // Expected: detached hashing observes the parent cancellation.
        }

        let server = try await MCPServerPolicy.load(policy: policy).onlyElement
        let revalidateReady = expectation(
            description: "cancelled revalidation is ready"
        )
        let revalidateGate = ExecutableCancellationGate()
        let revalidateTask = Task.detached {
            revalidateReady.fulfill()
            await revalidateGate.wait()
            try await MCPServerPolicy.revalidate(server, policy: policy)
        }
        await fulfillment(of: [revalidateReady], timeout: 2)
        revalidateTask.cancel()
        await revalidateGate.release()
        do {
            try await revalidateTask.value
            XCTFail("A cancelled executable revalidation must not complete")
        } catch is CancellationError {
            // Expected.
        }
    }

    func testCapabilityBindingsHaveStableServerOrdering() throws {
        let alpha = validatedServer(
            name: "alpha",
            executable: "Tools/alpha-server",
            arguments: ["--mode", "safe"],
            identity: fileIdentity(inode: 101)
        )
        let zeta = validatedServer(
            name: "zeta",
            executable: "Tools/zeta-server",
            arguments: ["--format", "json"],
            identity: fileIdentity(inode: 202)
        )

        let forward = try MCPServerPolicy.capabilityBindings(for: [alpha, zeta])
        let reversed = try MCPServerPolicy.capabilityBindings(for: [zeta, alpha])

        XCTAssertEqual(forward.map(\.name), ["alpha", "zeta"])
        XCTAssertEqual(reversed, forward)
    }

    func testCapabilityBindingHashesArgumentsInOrder() throws {
        let identity = fileIdentity()
        let original = try MCPServerPolicy.capabilityBindings(for: [
            validatedServer(
                arguments: ["--profile", "local", "--read-only"],
                identity: identity
            ),
        ]).onlyElement
        let sameConfiguration = try MCPServerPolicy.capabilityBindings(for: [
            validatedServer(
                arguments: ["--profile", "local", "--read-only"],
                identity: identity
            ),
        ]).onlyElement
        let reorderedArguments = try MCPServerPolicy.capabilityBindings(for: [
            validatedServer(
                arguments: ["local", "--profile", "--read-only"],
                identity: identity
            ),
        ]).onlyElement
        let changedArgument = try MCPServerPolicy.capabilityBindings(for: [
            validatedServer(
                arguments: ["--profile", "remote", "--read-only"],
                identity: identity
            ),
        ]).onlyElement

        XCTAssertEqual(sameConfiguration, original)
        XCTAssertEqual(sameConfiguration.argumentsSHA256, original.argumentsSHA256)
        XCTAssertNotEqual(reorderedArguments, original)
        XCTAssertNotEqual(reorderedArguments.argumentsSHA256, original.argumentsSHA256)
        XCTAssertNotEqual(changedArgument, original)
        XCTAssertNotEqual(changedArgument.argumentsSHA256, original.argumentsSHA256)
    }

    func testCapabilityBindingChangesWithExecutableConfigurationOrIdentity() throws {
        let original = try MCPServerPolicy.capabilityBindings(for: [
            validatedServer(
                executable: "Tools/server-a",
                arguments: ["--safe"],
                identity: fileIdentity(inode: 41)
            ),
        ]).onlyElement
        let changedExecutable = try MCPServerPolicy.capabilityBindings(for: [
            validatedServer(
                executable: "Tools/server-b",
                arguments: ["--safe"],
                identity: fileIdentity(inode: 41)
            ),
        ]).onlyElement
        let changedIdentity = try MCPServerPolicy.capabilityBindings(for: [
            validatedServer(
                executable: "Tools/server-a",
                arguments: ["--safe"],
                identity: fileIdentity(inode: 42)
            ),
        ]).onlyElement

        XCTAssertNotEqual(changedExecutable, original)
        XCTAssertNotEqual(changedIdentity, original)
    }

    func testCapabilityBindingChangesWithExecutableDigest() throws {
        let identity = fileIdentity(inode: 73)
        let original = try MCPServerPolicy.capabilityBindings(for: [
            validatedServer(
                identity: identity,
                executableSHA256: String(repeating: "a", count: 64)
            ),
        ]).onlyElement
        let changedDigest = try MCPServerPolicy.capabilityBindings(for: [
            validatedServer(
                identity: identity,
                executableSHA256: String(repeating: "b", count: 64)
            ),
        ]).onlyElement

        XCTAssertNotEqual(changedDigest, original)
        XCTAssertNotEqual(
            changedDigest.executableSHA256,
            original.executableSHA256
        )
    }

    func testProviderRetainsDigestsWithoutRawArgumentsOrExecutableContent() throws {
        let privateArgument = "token=do-not-persist-this-value"
        let privateExecutableContent = "private-executable-content-marker"
        let executableDigest = sha256(Data(privateExecutableContent.utf8))
        let binding = try MCPServerPolicy.capabilityBindings(for: [
            validatedServer(
                arguments: ["--credential", privateArgument],
                executableSHA256: executableDigest
            ),
        ]).onlyElement
        let provider = MCPToolProvider(
            routes: [:],
            serverBindings: [binding],
            requestApproval: { _, _ in false },
            onEvent: { _, _, _, _ in }
        )

        XCTAssertEqual(provider.serverBindings, [binding])
        XCTAssertFalse(binding.argumentsSHA256.contains(privateArgument))
        XCTAssertEqual(binding.executableSHA256, executableDigest)

        let encoded = try JSONEncoder().encode(provider.serverBindings)
        let payload = try XCTUnwrap(String(data: encoded, encoding: .utf8))
        XCTAssertFalse(payload.contains(privateArgument))
        XCTAssertFalse(payload.contains("--credential"))
        XCTAssertFalse(payload.contains(privateExecutableContent))
        let objects = try XCTUnwrap(
            JSONSerialization.jsonObject(with: encoded) as? [[String: Any]]
        )
        let object = try XCTUnwrap(objects.first)
        XCTAssertNil(object["arguments"])
        XCTAssertNotNil(object["argumentsSHA256"])
        XCTAssertNotNil(object["executableSHA256"])
    }

    func testStdioTransportUsesNewlineDelimitedJSONRPC() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let serverURL = root.appendingPathComponent("server.command")
        let script = #"""
            #!/bin/sh
            IFS= read -r initialize
            printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"fixture","version":"1"}}}'
            IFS= read -r initialized
            IFS= read -r list_tools
            printf '%s\n' '{"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"echo","description":"Echo","inputSchema":{"type":"object","properties":{},"required":[]}}]}}'
            IFS= read -r call_tool
            printf '%s\n' '{"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"stdio-ok"}],"isError":false}}'
            """#
        try Data(script.utf8).write(to: serverURL)
        XCTAssertEqual(chmod(serverURL.path, 0o700), 0)
        let policy = WorkspacePathPolicy(rootURL: root)
        let identity = try policy.fileIdentity(at: "server.command")
        let validated = MCPServerPolicy.ValidatedServer(
            configuration: .init(
                name: "fixture",
                executable: "server.command",
                arguments: []
            ),
            executableURL: try policy.existingFileURL(for: "server.command"),
            identity: identity,
            executableSHA256: sha256(Data(script.utf8))
        )
        let transport = try await MCPStdioTransport(server: validated, policy: policy)
        let client = MCPClient(transport: transport)
        defer { Task { await transport.close() } }

        try await client.initialize()
        let toolNames = try await client.listTools().map(\.name)
        let callResult = try await client.callTool(name: "echo", arguments: [:])
        XCTAssertEqual(toolNames, ["echo"])
        XCTAssertEqual(callResult, "stdio-ok")
        await transport.close()
    }

    func testCancelledStdioRequestJoinsSilentPipeReader() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let script = #"""
            #!/bin/sh
            IFS= read -r request || exit 1
            printf '%s' ready > "$LLMINI_WORKSPACE/request.ready"
            while IFS= read -r request; do :; done
            """#
        let (policy, server) = try executableFixture(in: root, script: script)
        let transport = try await MCPStdioTransport(server: server, policy: policy)
        let client = MCPClient(transport: transport)
        let request = Task { try await client.listTools() }
        let marker = root.appendingPathComponent("request.ready")
        for _ in 0..<200 {
            if FileManager.default.fileExists(atPath: marker.path) { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: marker.path))
        let completed = expectation(description: "silent stdio reader joined")
        let observer = Task { () -> Bool in
            defer { completed.fulfill() }
            do {
                _ = try await request.value
                return false
            } catch {
                return error is CancellationError
            }
        }
        request.cancel()
        await fulfillment(of: [completed], timeout: 2)
        await transport.close()
        let wasCancelled = await observer.value
        XCTAssertTrue(wasCancelled)
    }

    func testCancelledStdioRequestJoinsReaderWhenServerIgnoresTERM() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let script = #"""
            #!/bin/sh
            trap '' TERM
            # Publish a complete PID before the test can observe the file.
            printf '%s' "$$" > "$LLMINI_WORKSPACE/server.tmp" && /bin/mv "$LLMINI_WORKSPACE/server.tmp" "$LLMINI_WORKSPACE/server.pid"
            IFS= read -r request || exit 1
            printf '%s' ready > "$LLMINI_WORKSPACE/request.ready"
            exec /bin/sleep 30
            """#
        let (policy, server) = try executableFixture(in: root, script: script)
        let transport = try await MCPStdioTransport(server: server, policy: policy)
        defer { Task { await transport.close() } }
        var fixturePID: Int32?
        defer {
            if let fixturePID, fixturePID > 1 { Darwin.kill(fixturePID, SIGKILL) }
        }
        let client = MCPClient(transport: transport)
        let request = Task { try await client.listTools() }
        let pidFile = root.appendingPathComponent("server.pid")
        try await waitForFixtureFile(pidFile)
        fixturePID = try fixtureProcessID(at: pidFile)
        try await waitForFixtureFile(root.appendingPathComponent("request.ready"))
        let completed = expectation(description: "TERM-ignoring stdout reader joined")
        let observer = Task { () -> Bool in
            defer { completed.fulfill() }
            do {
                _ = try await request.value
                return false
            } catch {
                return error is CancellationError
            }
        }
        let started = ContinuousClock.now
        request.cancel()
        await fulfillment(of: [completed], timeout: 2)
        XCTAssertLessThan(started.duration(to: .now), .seconds(2))
        let pid = try XCTUnwrap(fixturePID)
        XCTAssertEqual(Darwin.kill(pid, 0), 0, "Cancellation must not rely on child exit")
        // Kill only the PID written by this fixture, even on a regression where
        // the old blocking reader has not completed. No process-group signals.
        Darwin.kill(pid, SIGKILL)
        fixturePID = nil
        await transport.close()
        let wasCancelled = await observer.value
        XCTAssertTrue(wasCancelled)
    }

    func testLargeStdioRequestTimesOutWhenServerNeverReadsStdin() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let script = #"""
            #!/bin/sh
            trap '' TERM
            # Publish a complete PID before the test can observe the file.
            printf '%s' "$$" > "$LLMINI_WORKSPACE/server.tmp" && /bin/mv "$LLMINI_WORKSPACE/server.tmp" "$LLMINI_WORKSPACE/server.pid"
            printf '%s' ready > "$LLMINI_WORKSPACE/server.ready"
            exec /bin/sleep 30
            """#
        let (policy, server) = try executableFixture(in: root, script: script)
        let transport = try await MCPStdioTransport(server: server, policy: policy)
        defer { Task { await transport.close() } }
        var fixturePID: Int32?
        defer {
            if let fixturePID, fixturePID > 1 { Darwin.kill(fixturePID, SIGKILL) }
        }
        let pidFile = root.appendingPathComponent("server.pid")
        try await waitForFixtureFile(pidFile)
        fixturePID = try fixtureProcessID(at: pidFile)
        try await waitForFixtureFile(root.appendingPathComponent("server.ready"))
        let client = MCPClient(transport: transport, requestTimeout: .milliseconds(150))
        let completed = expectation(description: "blocked stdin writer joined")
        let started = ContinuousClock.now
        let observer = Task { () -> MCPRuntimeError? in
            defer { completed.fulfill() }
            do {
                _ = try await client.callTool(
                    name: "blocked",
                    arguments: ["payload": .string(String(repeating: "x", count: 240 * 1_024))]
                )
                return nil
            } catch {
                return error as? MCPRuntimeError
            }
        }
        await fulfillment(of: [completed], timeout: 2)
        XCTAssertLessThan(started.duration(to: .now), .seconds(2))
        let pid = try XCTUnwrap(fixturePID)
        XCTAssertEqual(Darwin.kill(pid, 0), 0, "Timeout must not rely on child exit")
        Darwin.kill(pid, SIGKILL)
        fixturePID = nil
        await transport.close()
        let failure = await observer.value
        XCTAssertEqual(failure, .timedOut)
    }

    func testClosingStdioTransportEndsHelpersTheServerStarted() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let script = #"""
            #!/bin/sh
            /bin/sleep 60 &
            printf '%s' "$!" > "$LLMINI_WORKSPACE/helper.tmp" && /bin/mv "$LLMINI_WORKSPACE/helper.tmp" "$LLMINI_WORKSPACE/helper.pid"
            while IFS= read -r request; do :; done
            """#
        let (policy, server) = try executableFixture(in: root, script: script)
        let transport = try await MCPStdioTransport(server: server, policy: policy)
        let pidFile = root.appendingPathComponent("helper.pid")
        try await waitForFixtureFile(pidFile)
        let helper = try fixtureProcessID(at: pidFile)
        // Kill only this fixture's helper if the transport leaves it running.
        defer { if MCPProcessTree.identity(of: helper) != nil { Darwin.kill(helper, SIGKILL) } }
        XCTAssertNotNil(MCPProcessTree.identity(of: helper))

        await transport.close()

        let exited = await waitForExit(helper, timeout: .seconds(2))
        XCTAssertTrue(exited, "A helper in the server's process group must end with the server")
    }

    func testClosingStdioTransportKillsAServerTreeThatIgnoresTERM() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let script = #"""
            #!/bin/sh
            trap '' TERM
            /bin/sleep 60 &
            printf '%s' "$!" > "$LLMINI_WORKSPACE/helper.tmp" && /bin/mv "$LLMINI_WORKSPACE/helper.tmp" "$LLMINI_WORKSPACE/helper.pid"
            printf '%s' "$$" > "$LLMINI_WORKSPACE/server.tmp" && /bin/mv "$LLMINI_WORKSPACE/server.tmp" "$LLMINI_WORKSPACE/server.pid"
            while IFS= read -r request; do :; done
            exec /bin/sleep 60
            """#
        let (policy, server) = try executableFixture(in: root, script: script)
        let transport = try await MCPStdioTransport(server: server, policy: policy)
        let helperFile = root.appendingPathComponent("helper.pid")
        let serverFile = root.appendingPathComponent("server.pid")
        try await waitForFixtureFile(helperFile)
        try await waitForFixtureFile(serverFile)
        let helper = try fixtureProcessID(at: helperFile)
        let serverPID = try fixtureProcessID(at: serverFile)
        defer {
            for pid in [helper, serverPID] where MCPProcessTree.identity(of: pid) != nil {
                Darwin.kill(pid, SIGKILL)
            }
        }

        // Verify the fixture's TERM disposition before cleanup is allowed to
        // escalate; close is now intentionally faster than the old 3 s grace.
        Darwin.kill(helper, SIGTERM)
        try await Task.sleep(for: .milliseconds(100))
        XCTAssertNotNil(MCPProcessTree.identity(of: helper), "The fixture ignores SIGTERM")
        await transport.close()

        let helperExited = await waitForExit(helper, timeout: MCPProcessTree.terminationGrace + .seconds(3))
        let serverExited = await waitForExit(serverPID, timeout: .seconds(1))
        XCTAssertTrue(helperExited, "A helper that ignores SIGTERM is killed after the grace period")
        XCTAssertTrue(serverExited, "A server that ignores SIGTERM is killed after the grace period")
    }

    func testProcessTreeFindsHelpersOnlyUnderTheRecordedServer() async throws {
        let process = Process()
        TestProcessRegistry.shared.register(process)
        process.executableURL = URL(fileURLWithPath: "/bin/sh")
        process.arguments = ["-c", "/bin/sleep 30 & wait"]
        try process.run()
        let server = try XCTUnwrap(MCPProcessTree.identity(of: process.processIdentifier))
        XCTAssertTrue(MCPProcessTree.leadsOwnProcessGroup(server), "Foundation starts the server in its own process group")
        var helpers: [MCPProcessTree.Identity] = []
        for _ in 0..<200 where helpers.isEmpty {
            helpers = MCPProcessTree.descendants(of: server)
            if helpers.isEmpty { try await Task.sleep(for: .milliseconds(10)) }
        }
        XCTAssertEqual(helpers.count, 1)
        let reused = MCPProcessTree.Identity(pid: server.pid, startMicroseconds: server.startMicroseconds + 1)
        XCTAssertTrue(MCPProcessTree.descendants(of: reused).isEmpty, "A PID with another start time is not the server")

        MCPProcessTree.terminate(server, leadsGroup: true, grace: .milliseconds(200))

        let serverExited = await waitForExit(server.pid, timeout: .seconds(2))
        XCTAssertTrue(serverExited)
        for helper in helpers {
            let exited = await waitForExit(helper.pid, timeout: .seconds(2))
            XCTAssertTrue(exited)
        }
    }

    /// True once `pid` is gone or a zombie.
    private func waitForExit(_ pid: Int32, timeout: Duration) async -> Bool {
        let deadline = ContinuousClock.now + timeout
        while MCPProcessTree.identity(of: pid) != nil {
            guard ContinuousClock.now < deadline else { return false }
            try? await Task.sleep(for: .milliseconds(20))
        }
        return true
    }

    private func waitForFixtureFile(_ url: URL) async throws {
        for _ in 0..<200 {
            if FileManager.default.fileExists(atPath: url.path) { return }
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTFail("Fixture did not publish \(url.lastPathComponent)")
        throw MCPRuntimeError.serverUnavailable("fixture did not start")
    }

    private func fixtureProcessID(at url: URL) throws -> Int32 {
        let text = try String(contentsOf: url, encoding: .utf8)
        let pid = try XCTUnwrap(Int32(text.trimmingCharacters(in: .whitespacesAndNewlines)))
        guard pid > 1 else {
            throw MCPRuntimeError.serverUnavailable("invalid fixture PID")
        }
        return pid
    }

    private func makeWorkspace() throws -> URL {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("LLMini-MCP-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    private func executableFixture(
        in root: URL,
        script: String
    ) throws -> (WorkspacePathPolicy, MCPServerPolicy.ValidatedServer) {
        let executable = root.appendingPathComponent("server.command")
        try Data(script.utf8).write(to: executable)
        XCTAssertEqual(chmod(executable.path, 0o700), 0)
        let policy = WorkspacePathPolicy(rootURL: root)
        return (
            policy,
            MCPServerPolicy.ValidatedServer(
                configuration: .init(name: "fixture", executable: "server.command"),
                executableURL: try policy.existingFileURL(for: "server.command"),
                identity: try policy.fileIdentity(at: "server.command"),
                executableSHA256: sha256(Data(script.utf8))
            )
        )
    }

    private func validatedServer(
        name: String = "local",
        executable: String = "Tools/server",
        arguments: [String] = [],
        identity: RegularFileIdentity? = nil,
        executableSHA256: String = String(repeating: "e", count: 64)
    ) -> MCPServerPolicy.ValidatedServer {
        MCPServerPolicy.ValidatedServer(
            configuration: .init(
                name: name,
                executable: executable,
                arguments: arguments
            ),
            executableURL: URL(fileURLWithPath: "/workspace")
                .appendingPathComponent(executable),
            identity: identity ?? fileIdentity(),
            executableSHA256: executableSHA256
        )
    }

    private func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private func toolDescriptors(count: Int) -> [MCPToolDescriptor] {
        (0..<count).map { index in
            MCPToolDescriptor(
                name: "tool_\(index)",
                description: "Synthetic tool \(index)",
                inputSchema: .object([
                    "type": .string("object"),
                    "properties": .object([:]),
                    "required": .array([]),
                ])
            )
        }
    }

    private func wireDescriptor(
        name: String,
        description: String = ""
    ) -> JSONValue {
        .object([
            "name": .string(name),
            "description": .string(description),
            "inputSchema": .object([
                "type": .string("object"),
                "properties": .object([:]),
                "required": .array([]),
            ]),
        ])
    }

    private func toolPage(
        _ descriptors: [JSONValue],
        nextCursor: String? = nil
    ) -> JSONValue {
        var page: [String: JSONValue] = ["tools": .array(descriptors)]
        if let nextCursor { page["nextCursor"] = .string(nextCursor) }
        return .object(page)
    }

    private func fileIdentity(inode: UInt64 = 17) -> RegularFileIdentity {
        RegularFileIdentity(
            device: 3,
            inode: inode,
            size: 4_096,
            modificationSeconds: 1_000,
            modificationNanoseconds: 123,
            changeSeconds: 1_001,
            changeNanoseconds: 456
        )
    }
}

extension MCPRuntimeTests {
    private actor ImageReceipts {
        var images: [MCPImage] = []
        func record(_ incoming: [MCPImage]) { images += incoming }
    }

    private actor RestartApprovals {
        var launches = 0
        var allowRestart = true
        func approve() -> Bool { launches += 1; return launches == 1 || allowRestart }
        func setRestart(_ value: Bool) { allowRestart = value }
    }

    func testP8ASixMiBImageUsesBoundedVisionInputAndTextOnlyPlaceholder() async throws {
        let f = try await fixture292()
        let transport = try await transport292(f)
        let client = MCPClient(transport: transport, requestTimeout: .seconds(15))
        try await client.initialize()
        let arguments: [String: JSONValue] = ["value": .string("image_6mb")]
        let textOnly = try await client.callToolResult(name: "echo", arguments: arguments)
        XCTAssertTrue(textOnly.images.isEmpty)
        XCTAssertTrue(textOnly.text.contains("2048×1024 pixels"))
        XCTAssertTrue(textOnly.text.contains("bytes"))
        XCTAssertTrue(textOnly.text.contains("image input unavailable"))
        XCTAssertLessThan(textOnly.text.utf8.count, 512)
        XCTAssertFalse(textOnly.text.contains("iVBOR"))
        let vision = try await client.callToolResult(name: "echo", arguments: arguments, acceptsImages: true)
        let image = try XCTUnwrap(vision.images.onlyElement)
        XCTAssertEqual(image.width, 1536)
        XCTAssertEqual(image.height, 768)
        XCTAssertLessThanOrEqual(image.data.count, MCPImage.maximumPreparedBytes)
        XCTAssertNotNil(CGImageSourceCreateWithData(image.data as CFData, nil))
        XCTAssertLessThan(vision.text.utf8.count, 512)
        XCTAssertFalse(vision.text.contains("iVBOR"))
        var observation = MCPImageObservation()
        observation.append(vision.images, tool: "mcp__blender__get_viewport_screenshot")
        let mlx = try XCTUnwrap(observation.merging(Chat.Message.user("Existing observation")))
        let gguf = try XCTUnwrap(observation.merging(GGUFChatMessage(role: "user", content: "Existing observation")))
        XCTAssertEqual(mlx.images.count, 1)
        XCTAssertEqual(gguf.mediaData, [image.data])
        XCTAssertTrue(mlx.content.contains("Existing observation"))
        XCTAssertTrue(gguf.content.contains("mcp__blender__get_viewport_screenshot"))
        for _ in 0..<10 { observation.append(vision.images, tool: "more") }
        XCTAssertEqual(observation.images.count, MCPImage.maximumCount)
        XCTAssertEqual(observation.sources.count, MCPImage.maximumCount)
        observation = MCPImageObservation()
        XCTAssertNil(try observation.merging(nil as Chat.Message?))
        XCTAssertNil(observation.merging(nil as GGUFChatMessage?))
        let after = try await client.callTool(name: "echo", arguments: ["value": .string("still-live")])
        XCTAssertEqual(after, "still-live")
    }

    @MainActor func testP8AOversizedFrameFailsOnlyItsCallAndKeepsSameProcessAndReadyStatus() async throws {
        let f = try await fixture292()
        defer { try? FileManager.default.removeItem(at: f.root) }
        let events = ImageReceipts()
        let settings = MCPProjectSettings(), snapshot = try MCPServerPolicy.readConfiguration(policy: f.policy)
        let sink = settings.reporter(project: f.root, revision: snapshot.revision, lane: UUID())
        let loaded = try await MCPToolProvider.load(policy: f.policy, servers: [f.server],
            requestLaunchApproval: { _, _ in true }, requestToolApproval: { _, _ in true },
            onEvent: { _, _, _, _ in }, status: sink, acceptsImages: true, onImages: { _, images in await events.record(images) })
        let provider = try XCTUnwrap(loaded)
        addTeardownBlock { try? await provider.finishRun() }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let name = try XCTUnwrap(provider.definitions.first?.name)
        let context = AgentRuntime.ToolExecutionContext(taskID: UUID(), workspaceRoot: f.root, permissionProfile: [.networkAccess])
        let failed = await runtime.execute(.init(name: name, arguments: ["value": .string("oversized_frame")]), context: context)
        XCTAssertFalse(failed.succeeded)
        XCTAssertTrue(failed.content.contains("response was discarded"))
        XCTAssertEqual(settings.state(server: "fixture", project: f.root, revision: snapshot.revision), .ready(1))
        let healthy = await runtime.execute(.init(name: name, arguments: ["value": .string("after-oversize")]), context: context)
        XCTAssertTrue(healthy.succeeded)
        XCTAssertEqual(healthy.content, "after-oversize")
        XCTAssertEqual(try f.events().filter { $0["event"] as? String == "start" }.count, 1)
        try await provider.finishRun()
    }

    func testP8ADiscardedFramesRespectLateIdentifiersNotificationsAndServerRequests() async throws {
        let f = try await fixture292()
        let transport = try await transport292(f)
        let client = MCPClient(transport: transport, requestTimeout: .seconds(15))
        try await client.initialize()
        do {
            _ = try await client.callTool(name: "echo", arguments: ["value": .string("oversized_tail_id")])
            XCTFail("Oversized response succeeded")
        } catch { XCTAssertEqual(error as? MCPRuntimeError, .outputTooLarge) }
        for fault in ["oversized_notification", "oversized_server_request"] {
            let result = try await client.callTool(name: "echo", arguments: ["value": .string(fault)])
            XCTAssertEqual(result, "after-large-server-message")
        }
        let reply = try XCTUnwrap(f.events().first { $0["event"] as? String == "server_reply" }?["response"] as? [String: Any])
        XCTAssertEqual(reply["id"] as? String, "large-server-request")
        XCTAssertEqual((reply["error"] as? [String: Any])?["code"] as? Int, -32600)
        XCTAssertEqual(try f.events().filter { $0["event"] as? String == "start" }.count, 1)
    }

    func testP8ABlenderSchemaDiscoversAll28ToolsAndDeliversScreenshotWithoutBase64Events() async throws {
        let f = try await fixture292(mode: "blender_images")
        defer { try? FileManager.default.removeItem(at: f.root) }
        let fixtureURL = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures/MCP/blender-tools.json")
        try FileManager.default.copyItem(at: fixtureURL, to: f.root.appendingPathComponent("blender-tools.json"))
        let images = ImageReceipts(), events = Review3Events()
        let loaded = try await MCPToolProvider.load(policy: f.policy, servers: [f.server],
            requestLaunchApproval: { _, _ in true }, requestToolApproval: { _, _ in true },
            onEvent: { _, _, text, _ in await events.append(text) }, acceptsImages: true,
            onImages: { _, incoming in await images.record(incoming) })
        let provider = try XCTUnwrap(loaded)
        addTeardownBlock { try? await provider.finishRun() }
        XCTAssertEqual(provider.definitions.count, 28)
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let name = MCPToolProvider.exposedName(serverName: "fixture", originalName: "get_viewport_screenshot")
        let context = AgentRuntime.ToolExecutionContext(taskID: UUID(), workspaceRoot: f.root, permissionProfile: [.networkAccess])
        let result = await runtime.execute(.init(name: name, arguments: [:]), context: context)
        XCTAssertTrue(result.succeeded, result.content)
        let retained = await images.images, recorded = await events.texts
        XCTAssertEqual(retained.count, 1)
        XCTAssertTrue(recorded.allSatisfy { $0.utf8.count < 512 && !$0.contains("iVBOR") })
        XCTAssertFalse(result.content.contains("iVBOR"))
        try await provider.finishRun()
    }

    func testP8ADeadServerRequiresFreshApprovalAndNeverReplaysFailedInvocation() async throws {
        let f = try await fixture292()
        defer { try? FileManager.default.removeItem(at: f.root) }
        let approvals = RestartApprovals()
        let loaded = try await MCPToolProvider.load(policy: f.policy, servers: [f.server],
            requestLaunchApproval: { _, _ in await approvals.approve() }, requestToolApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        let provider = try XCTUnwrap(loaded)
        addTeardownBlock { try? await provider.finishRun() }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let name = try XCTUnwrap(provider.definitions.first?.name)
        let context = AgentRuntime.ToolExecutionContext(taskID: UUID(), workspaceRoot: f.root, permissionProfile: [.networkAccess])
        let failed = await runtime.execute(.init(name: name, arguments: ["value": .string("exit_now")]), context: context)
        XCTAssertFalse(failed.succeeded)
        XCTAssertTrue(failed.content.contains("server stopped"))
        XCTAssertTrue(failed.content.contains("fresh launch approval"))
        XCTAssertTrue(failed.content.contains("Do not repeat"))
        await approvals.setRestart(false)
        let denied = await runtime.execute(.init(name: name, arguments: ["value": .string("not-sent")]), context: context)
        XCTAssertFalse(denied.succeeded)
        XCTAssertTrue(denied.content.contains("Restart was not approved"))
        XCTAssertEqual(try f.events().filter { $0["event"] as? String == "start" }.count, 1)
        await approvals.setRestart(true)
        let restarted = await runtime.execute(.init(name: name, arguments: ["value": .string("after-restart")]), context: context)
        XCTAssertTrue(restarted.succeeded, restarted.content)
        XCTAssertEqual(restarted.content, "after-restart")
        XCTAssertEqual(try f.events().filter { $0["event"] as? String == "start" }.count, 2)
        let calls = try f.events().filter { $0["method"] as? String == "tools/call" }
        XCTAssertEqual(calls.count, 2)
        let launches = await approvals.launches
        XCTAssertEqual(launches, 3)
        try await provider.finishRun()
    }

    func testP8ARestartRevalidatesExecutablePinAndDiscoveredSchema() async throws {
        for change in ["executable", "schema"] {
            let f = try await fixture292()
            let loaded = try await MCPToolProvider.load(policy: f.policy, servers: [f.server],
                requestLaunchApproval: { _, _ in true }, requestToolApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
            let provider = try XCTUnwrap(loaded)
            addTeardownBlock { try? await provider.finishRun(); try? FileManager.default.removeItem(at: f.root) }
            let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
            let name = try XCTUnwrap(provider.definitions.first?.name)
            let context = AgentRuntime.ToolExecutionContext(taskID: UUID(), workspaceRoot: f.root, permissionProfile: [.networkAccess])
            let crash = await runtime.execute(.init(name: name, arguments: ["value": .string("exit_now")]), context: context)
            XCTAssertFalse(crash.succeeded)
            if change == "executable" {
                let path = f.root.appendingPathComponent("server.py")
                var data = try Data(contentsOf: path); data.append(contentsOf: "\n# changed\n".utf8)
                try data.write(to: path)
            } else { try Data().write(to: f.root.appendingPathComponent("change-schema")) }
            let result = await runtime.execute(.init(name: name, arguments: ["value": .string("must-not-reach-server")]), context: context)
            XCTAssertFalse(result.succeeded, change)
            XCTAssertTrue(result.content.contains("server stopped"), result.content)
            if change == "schema" { XCTAssertTrue(result.content.contains("tools changed"), result.content) }
            let events = try f.events()
            XCTAssertEqual(events.filter { $0["method"] as? String == "tools/call" }.count, 1)
            XCTAssertEqual(events.filter { $0["event"] as? String == "start" }.count, change == "executable" ? 1 : 2)
            try await provider.finishRun()
        }
    }

    func testP8AConcurrentCallsShareOneRestartAndFinishedRunCannotRelaunch() async throws {
        let f = try await fixture292()
        let approvals = RestartApprovals()
        let loaded = try await MCPToolProvider.load(policy: f.policy, servers: [f.server],
            requestLaunchApproval: { _, _ in await approvals.approve() }, requestToolApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        let provider = try XCTUnwrap(loaded)
        addTeardownBlock { try? await provider.finishRun(); try? FileManager.default.removeItem(at: f.root) }
        let client = try XCTUnwrap(provider.routes.values.first?.client)
        do { _ = try await client.callTool(name: "echo", arguments: ["value": .string("exit_now")]); XCTFail("Server did not exit") } catch {}
        async let first = client.callTool(name: "echo", arguments: ["value": .string("first")])
        async let second = client.callTool(name: "echo", arguments: ["value": .string("second")])
        let results = try await [first, second]
        XCTAssertEqual(results, ["first", "second"])
        let launches = await approvals.launches
        XCTAssertEqual(launches, 2)
        try await provider.finishRun()
        do { _ = try await client.callTool(name: "echo", arguments: [:]); XCTFail("Finished run restarted") }
        catch { XCTAssertTrue(MCPToolResultText.diagnostic(error).contains("run has ended")) }
        XCTAssertEqual(try f.events().filter { $0["event"] as? String == "start" }.count, 2)
    }

    func testP8AStructuredImageDuplicatesCannotLeakIntoText() throws {
        let image: JSONValue = .object(["type": .string("image"), "mimeType": .string("image/png"),
            "data": .string("PRIVATE_BASE64"), "blob": .string("PRIVATE_BLOB")])
        let projected = MCPImage.textProjection(.object(["nested": .array([image]), "answer": .int(42)]))
        let json = try JSONSerialization.data(withJSONObject: projected.anyValue)
        let text = try XCTUnwrap(String(data: json, encoding: .utf8))
        XCTAssertFalse(text.contains("PRIVATE_"))
        XCTAssertTrue(text.contains("42"))
        XCTAssertTrue(text.contains("image bytes omitted"))
    }
}

private extension Array {
    var onlyElement: Element {
        get throws {
            try XCTUnwrap(first)
        }
    }
}


extension MCPRuntimeTests {
    private struct Fixture292 {
        let root: URL
        let policy: WorkspacePathPolicy
        let server: MCPServerPolicy.ValidatedServer
        func events() throws -> [[String: Any]] {
            let url = root.appendingPathComponent("mcp-events.jsonl")
            guard FileManager.default.fileExists(atPath: url.path) else { return [] }
            return try String(contentsOf: url, encoding: .utf8).split(separator: "\n").compactMap {
                try JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]
            }
        }
    }

    private func fixture292(mode: String = "normal", omittedDefaults: Bool = false,
                            instructions: JSONValue? = nil) async throws -> Fixture292 {
        let root = try makeWorkspace()
        let source = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures/MCP/server.py")
        try FileManager.default.copyItem(at: source, to: root.appendingPathComponent("server.py"))
        XCTAssertEqual(chmod(root.appendingPathComponent("server.py").path, 0o700), 0)
        let configuration = root.appendingPathComponent(".llmini")
        try FileManager.default.createDirectory(at: configuration, withIntermediateDirectories: true)
        var server: [String: Any] = ["name": "fixture", "executable": "server.py"]
        if !omittedDefaults {
            var arguments = [mode]
            if let instructions {
                let file = root.appendingPathComponent("instructions.json")
                try JSONEncoder().encode(instructions).write(to: file)
                arguments.append(file.path)
            }
            server["arguments"] = arguments
            server["enabled"] = true
        }
        try JSONSerialization.data(withJSONObject: ["servers": [server]]).write(to: configuration.appendingPathComponent("mcp.json"))
        let policy = WorkspacePathPolicy(rootURL: root)
        let servers = try await MCPServerPolicy.load(policy: policy)
        return Fixture292(root: root, policy: policy, server: try XCTUnwrap(servers.first))
    }

    private func transport292(_ fixture: Fixture292) async throws -> MCPStdioTransport {
        let transport = try await MCPStdioTransport(server: fixture.server, policy: fixture.policy)
        addTeardownBlock { try? await transport.closeAndWaitForTermination(); try? FileManager.default.removeItem(at: fixture.root) }
        return transport
    }

    func testInitializeReturnsServerInstructionsFromStdio() async throws {
        let instructions = "Call echo to verify the scene.\nUse one value at a time."
        let fixture = try await fixture292(instructions: .string(instructions))
        let transport = try await transport292(fixture)
        let client = MCPClient(transport: transport, requestTimeout: .seconds(3))
        let initialized = try await client.initialize() as Any
        XCTAssertEqual(initialized as? String, instructions)
    }

    func testBuild292LiteralConfigurationDefaultsReachTheRealStdioClient() async throws {
        let fixture = try await fixture292(omittedDefaults: true)
        XCTAssertTrue(fixture.server.configuration.enabled)
        XCTAssertEqual(fixture.server.configuration.arguments, [])
        let transport = try await transport292(fixture)
        let client = MCPClient(transport: transport, requestTimeout: .seconds(3))
        try await client.initialize()
        let tools = try await client.listTools()
        XCTAssertEqual(tools.map(\.name), ["echo"])
        let result = try await client.callTool(name: "echo", arguments: ["value": .string("literal-defaults")])
        XCTAssertEqual(result, "literal-defaults")
        for invalid in [#"{"servers":[{"name":"fixture","executable":"server.py","arguments":false}]}"#,
                        #"{"servers":[{"name":"fixture","executable":"server.py","enabled":"yes"}]}"#] {
            XCTAssertThrowsError(try JSONDecoder().decode(MCPProjectConfiguration.self, from: Data(invalid.utf8)))
        }
    }
}


extension MCPRuntimeTests {
    @MainActor
    func testAppMCPDiscoveryResetsAlwaysAllowAndKeepsNewOrChangedToolsOff() async throws {
        for change in ["schema", "new tool"] {
            let root = TestFixtureDirectory.root.appendingPathComponent(UUID().uuidString)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: root) }
            let source = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures/MCP/server.py")
            let command = root.appendingPathComponent("server.py"), storage = root.appendingPathComponent("registry.json")
            let bytes = try String(contentsOf: source, encoding: .utf8)
            try Data(bytes.utf8).write(to: command)
            try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: command.path)
            let secrets = MCPTestSecrets(), registry = MCPAppRegistry(storage: storage, secrets: secrets)
            try await registry.save(name: "Local tools", command: command.path, arguments: [], environment: [:], path: "/usr/bin:/bin")
            let server = try XCTUnwrap(registry.servers.first)
            await MCPConnectionTest.run(server: server, registry: registry)
            let catalog = try XCTUnwrap(registry.toolCatalog(scope: server.routeName))
            try MCPPermissionFixture.store("alwaysAllow", for: server, at: storage, catalog: catalog)
            if change == "schema" { try Data().write(to: root.appendingPathComponent("change-schema")) }
            else {
                let withNewTool = bytes.replacingOccurrences(of: "else ['echo']", with: "else ['echo', 'new_tool']")
                try Data(withNewTool.utf8).write(to: command)
            }
            let restored = MCPAppRegistry(storage: storage, secrets: secrets)
            let current = try XCTUnwrap(restored.servers.first)
            let provider = try await MCPToolProvider.load(policy: WorkspacePathPolicy(rootURL: root),
                servers: [restored.validated(current)], requestLaunchApproval: { _, _ in true },
                requestToolApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
            let review = change == "schema" ? "echo" : "new_tool"
            XCTAssertNil(provider?.routes[MCPToolProvider.exposedName(serverName: server.routeName, originalName: review)])
            XCTAssertEqual(restored.toolCatalog(scope: server.routeName)?.needsReview, [review])
            XCTAssertEqual(try MCPPermissionFixture.storedChoice(at: storage), "askEveryTime", change)
            try await provider?.finishRun()
        }
    }

    @MainActor
    func testAppStartupFailureReportsOnlyBoundedRedactedStderr() async throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let command = root.appendingPathComponent("server.py")
        try Data(#"""
        #!/usr/bin/python3
        import os
        os.write(2, b'discarded-prefix:' + b'x' * 4096)
        os.write(2, b'\x1b startup rejected token=fixture-secret-\nvalue\r\n\r\tFile "x.py"\r\t\nlast phrase=two\r\nwords: \xff\n')
        """#.utf8).write(to: command)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: command.path)
        let registry = MCPAppRegistry(secrets: MCPTestSecrets())
        try await registry.save(name: "Early exit", command: command.path, arguments: [],
            environment: ["TOKEN": "fixture-secret-value", "PHRASE": "two words"], path: "/usr/bin:/bin")
        let server = try XCTUnwrap(registry.servers.first)
        func check(_ reason: String) {
            guard let output = reason.components(separatedBy: "Server output: ").last, reason.contains("Server output: ") else {
                XCTFail("Missing startup stderr: \(reason)")
                return
            }
            XCTAssertTrue(output.contains(#"startup rejected token=[redacted] File "x.py" last phrase=[redacted]: �"#), reason)
            XCTAssertTrue(output.contains("\u{FFFD}"), reason)
            XCTAssertLessThanOrEqual(output.utf8.count, 2_048)
            XCTAssertFalse(output.contains("discarded-prefix"))
            XCTAssertFalse(output.contains("\u{1B}"))
            XCTAssertFalse(reason.contains("fixture-secret-value"))
        }
        await MCPConnectionTest.run(server: server, registry: registry)
        if case .failed(let reason) = registry.states[server.routeName] { check(reason) }
        else { XCTFail("Expected failure in Settings") }

        let settings = MCPProjectSettings(registry: registry)
        let status = settings.reporter(project: root, revision: "fixture", lane: UUID())
        let validated = try await registry.validated(server)
        do {
            let provider = try await MCPToolProvider.load(policy: WorkspacePathPolicy(rootURL: root), servers: [validated],
                requestLaunchApproval: { _, _ in true }, requestToolApproval: { _, _ in true }, onEvent: { _, _, _, _ in }, status: status)
            try await provider?.finishRun()
            XCTFail("Expected startup error for the chat")
        } catch {
            // The chat persists this error in assistant history.
            XCTAssertFalse(error.localizedDescription.contains("startup rejected"))
        }
        if case .failed(let reason) = settings.state(server: server.routeName, project: root, revision: "fixture") {
            check(reason)
        } else { XCTFail("Expected failure in the chat's MCP status") }
    }

    func testBuild292StderrFloodCannotBlockInitializeOrLeakIntoToolOutput() async throws {
        let f = try await fixture292(mode: "stderr")
        let transport = try await transport292(f)
        let client = MCPClient(transport: transport, requestTimeout: .seconds(3))
        try await client.initialize()
        let tools = try await client.listTools()
        XCTAssertEqual(tools.map(\.name), ["echo"])
        let text = try await client.callTool(name: "echo", arguments: [:])
        XCTAssertEqual(text, "fixture-ok")
    }
}


extension MCPRuntimeTests {
    private func wait292(_ predicate: () throws -> Bool) async throws {
        for _ in 0..<300 { if try predicate() { return }; try await Task.sleep(for: .milliseconds(10)) }
        XCTFail("Fixture did not reach its expected event")
    }

    private func probe292(_ value: String) -> JSONValue {
        .object(["arguments": .object(["value": .string(value)])])
    }

    func testBuild292StdioTransactionsSerializeConcurrentResponsesAndQueuedCancellation() async throws {
        let f = try await fixture292()
        let transport = try await transport292(f)
        let first = Task { try await transport.request(method: "probe", params: probe292("concurrent")) }
        try await wait292 { try f.events().contains { $0["method"] as? String == "probe" } }
        let second = Task { try await transport.request(method: "probe", params: probe292("second")) }
        let a = try await first.value, b = try await second.value
        XCTAssertTrue(String(describing: a).contains("first")); XCTAssertTrue(String(describing: b).contains("second"))
        XCTAssertEqual(try f.events().filter { $0["event"] as? String == "overlap" }.first?["count"] as? Int, 1)
        let held = Task { try await transport.request(method: "probe", params: probe292("gate")) }
        try await wait292 { try f.events().contains { $0["event"] as? String == "gate_ready" } }
        let queued = Task { try await transport.request(method: "probe", params: probe292("queued")) }
        try await Task.sleep(for: .milliseconds(50)); queued.cancel()
        do { _ = try await queued.value; XCTFail("Cancelled waiter wrote to the wire") } catch is CancellationError { }
        try Data().write(to: f.root.appendingPathComponent("release"))
        _ = try await held.value
        _ = try await transport.request(method: "probe", params: probe292("third"))
        XCTAssertFalse(try f.events().contains { String(describing: $0["params"]).contains("queued") })
    }

    func testBuild292CloseReleasesActiveAndQueuedTransactions() async throws {
        let f = try await fixture292()
        let transport = try await transport292(f)
        let held = Task { try await transport.request(method: "probe", params: probe292("gate")) }
        try await wait292 { try f.events().contains { $0["event"] as? String == "gate_ready" } }
        let queued = Task { try await transport.request(method: "probe", params: nil) }
        try await Task.sleep(for: .milliseconds(50))
        await transport.close()
        do { _ = try await held.value; XCTFail("Closed active request succeeded") } catch { }
        do { _ = try await queued.value; XCTFail("Closed queued request succeeded") } catch { }
    }
}


extension MCPRuntimeTests {
    func testBuild292RealWireRejectsInvalidJSONRPCEnvelopesAndIdentifierTypes() async throws {
        for fault in ["bad_version", "bool_id", "fraction_id", "both_result_error", "missing_result", "malformed"] {
            let f = try await fixture292()
            let transport = try await transport292(f)
            let client = MCPClient(transport: transport, requestTimeout: .seconds(2))
            do {
                _ = try await client.callTool(name: "echo", arguments: ["value": .string(fault)])
                XCTFail("Accepted malformed envelope: \(fault)")
            } catch let error as MCPRuntimeError {
                guard case .protocolError = error else { XCTFail("Expected protocol error for \(fault): \(error)"); continue }
            }
        }
    }
}


extension MCPRuntimeTests {
    func testBuild292ServerRequestsCannotMasqueradeAsMatchingClientResponses() async throws {
        for feature in ["server_ping", "server_unsupported"] {
            let f = try await fixture292()
            let transport = try await transport292(f)
            let client = MCPClient(transport: transport, requestTimeout: .seconds(2))
            let result = try await client.callTool(name: "echo", arguments: ["value": .string(feature)])
            if feature == "server_ping" { XCTAssertEqual(result, feature) }
            else {
                XCTAssertTrue(result.contains(feature), "The independent successful tool response must survive")
                XCTAssertTrue(result.contains("unsupported"))
            }
            let reply = try XCTUnwrap(f.events().first { $0["event"] as? String == "server_reply" }?["response"] as? [String: Any])
            XCTAssertEqual(reply["id"] as? Int, 1)
            if feature == "server_ping" { XCTAssertEqual((reply["result"] as? [String: Any])?.count, 0) }
            else { XCTAssertEqual((reply["error"] as? [String: Any])?["code"] as? Int, -32601) }
        }
    }
}


extension MCPRuntimeTests {
    func testBuild292InitializeRejectsUnsupportedVersionAndMalformedCapabilities() async throws {
        for mode in ["version", "bad_capabilities"] {
            let f = try await fixture292(mode: mode)
            let transport = try await transport292(f)
            let client = MCPClient(transport: transport, requestTimeout: .seconds(2))
            do { try await client.initialize(); XCTFail("Accepted unsupported negotiation") }
            catch let error as MCPRuntimeError { guard case .protocolError = error else { XCTFail("Wrong error"); continue } }
            XCTAssertFalse(try f.events().contains { $0["method"] as? String == "tools/list" })
        }
        let f = try await fixture292(mode: "no_tools")
        let transport = try await transport292(f)
        let client = MCPClient(transport: transport, requestTimeout: .seconds(2))
        try await client.initialize()
        let tools = try await client.listTools()
        XCTAssertTrue(tools.isEmpty)
        XCTAssertFalse(try f.events().contains { $0["method"] as? String == "tools/list" })
    }
}


extension MCPRuntimeTests {
    func testBuild292WireLimitExcludesNewlineAndAcceptsFragmentedOrCoalescedFrames() async throws {
        for fault in ["exact_frame", "fragmented_frame", "oversized_frame", "coalesced"] {
            let f = try await fixture292()
            let transport = try await transport292(f)
            do {
                let value = try await transport.request(method: "probe", params: probe292(fault))
                XCTAssertNotEqual(fault, "oversized_frame")
                if fault != "coalesced" { XCTAssertGreaterThan(value.asString()?.utf8.count ?? 0, 250000) }
                else { XCTAssertTrue(String(describing: value).contains("coalesced")) }
            } catch let error as MCPRuntimeError { XCTAssertEqual(fault, "oversized_frame"); XCTAssertEqual(error, .outputTooLarge) }
        }
    }
}


extension MCPRuntimeTests {
    private func provider292(_ f: Fixture292, timeout: Duration = .seconds(2),
                             approval: @escaping ToolApprovalRequest = { _, _ in true }) async throws -> MCPToolProvider {
        let transport = try await transport292(f)
        // The short timeout under test belongs to tools/call, not Python
        // process startup, initialization or discovery under a busy test host.
        let discovery = MCPClient(transport: transport, requestTimeout: .seconds(3))
        try await discovery.initialize()
        let tools = try await discovery.listTools()
        let client = MCPClient(transport: transport, requestTimeout: timeout)
        var routes: [String: MCPToolProvider.Route] = [:]
        try MCPToolProvider.registerRoutes(tools, serverName: "fixture", client: client, routes: &routes)
        return MCPToolProvider(routes: routes, requestApproval: approval, onEvent: { _, _, _, _ in })
    }

    func testBuild292MCPMappingHidesUnsupportedBinaryAndPreservesTruncationReceipt() async throws {
        let f = try await fixture292()
        let provider = try await provider292(f)
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let name = try XCTUnwrap(provider.definitions.first?.name)
        let context = AgentRuntime.ToolExecutionContext(taskID: UUID(), workspaceRoot: f.root, permissionProfile: [.networkAccess])
        let mixed = await runtime.execute(.init(name: name, arguments: ["value": .string("mixed_result")]), context: context)
        XCTAssertTrue(mixed.succeeded)
        XCTAssertTrue(mixed.content.contains("visible text")); XCTAssertTrue(mixed.content.contains("42"))
        XCTAssertTrue(mixed.content.contains("Text, images and structured results are supported"))
        XCTAssertFalse(mixed.content.contains("PRIVATE_")); XCTAssertFalse(mixed.wasTruncated)
        let large = await runtime.execute(.init(name: name, arguments: ["value": .string("large_result")]), context: context)
        XCTAssertTrue(large.succeeded); XCTAssertTrue(large.wasTruncated)
        XCTAssertLessThanOrEqual(large.content.utf8.count, AgentToolbox.maxToolOutputBytes)
        XCTAssertTrue(large.content.hasSuffix("…"))
    }
}


extension MCPRuntimeTests {
    func testBuild292MCPErrorTimeoutAndCrashNeverAutomaticallyReplayApprovedCalls() async throws {
        for fault in ["tool_error", "rpc_error", "hang", "crash"] {
            let f = try await fixture292()
            let provider = try await provider292(f, timeout: .milliseconds(100))
            let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
            let result = await runtime.execute(.init(name: try XCTUnwrap(provider.definitions.first?.name),
                arguments: ["value": .string(fault)]),
                context: .init(taskID: UUID(), workspaceRoot: f.root, permissionProfile: [.networkAccess]), maximumAttempts: 3)
            XCTAssertFalse(result.succeeded); XCTAssertEqual(result.attempt, 1)
            XCTAssertEqual(try f.events().filter { $0["method"] as? String == "tools/call" }.count, 1)
            if fault == "hang" { XCTAssertEqual(result.outcomeKind, .timedOut) }
        }
    }
}


extension MCPRuntimeTests {
    private actor Counter292 {
        var count = 0
        func add() { count += 1 }
    }

    func testBuild292NamespacesSeparatePunctuationDelimitersServersAndBuiltins() async throws {
        let pairs = [("a", "b__c"), ("a__b", "c"), ("a", "a.b"), ("a", "a_b"),
                     ("a", "read_file"), ("b", "read_file"), ("a", String(repeating: "x", count: 128))]
        let names = pairs.map { MCPToolProvider.exposedName(serverName: $0.0, originalName: $0.1) }
        XCTAssertEqual(Set(names).count, pairs.count)
        XCTAssertTrue(names.allSatisfy { $0.utf8.count <= AgentToolbox.maxToolNameBytes && $0 != "read_file" })
        let f = try await fixture292(mode: "names")
        let provider = try await provider292(f)
        XCTAssertEqual(provider.definitions.count, 4)
        let builtinCalls = Counter292()
        let builtin = AgentRuntime.ClosureToolProvider(definitions: [.init(name: "read_file", description: "Fixture builtin", permission: .readOnly)]) { _, _ in
            await builtinCalls.add(); return .success("builtin")
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [builtin, provider])
        let context = AgentRuntime.ToolExecutionContext(taskID: UUID(), workspaceRoot: f.root, permissionProfile: [.readOnly, .networkAccess])
        for route in provider.routes.values {
            let result = await runtime.execute(.init(name: route.exposedName, arguments: ["value": .string(route.originalName)]), context: context)
            XCTAssertTrue(result.succeeded); XCTAssertEqual(result.content, route.originalName)
        }
        let result = await runtime.execute(.init(name: "read_file", arguments: [:]), context: context)
        XCTAssertEqual(result.content, "builtin")
        let count = await builtinCalls.count
        XCTAssertEqual(count, 1)
    }
}


extension MCPRuntimeTests {
    func testBuild292OwnedShutdownJoinsHelpersAndAllowsCleanRestart() async throws {
        let f = try await fixture292(mode: "helpers")
        for _ in 0..<2 {
            let provider = try await provider292(f)
            let pids = try f.events().filter { ["start", "helper"].contains($0["event"] as? String ?? "") }.compactMap { $0["pid"] as? Int32 }
            XCTAssertGreaterThanOrEqual(pids.count, 2)
            try await provider.finishRun()
            for pid in pids { XCTAssertNil(MCPProcessTree.identity(of: pid), "Owned process still alive after joined shutdown") }
        }
    }
}


extension MCPRuntimeTests {
    func testBuild292MCPApprovalStatesTheActualHostProcessBoundary() {
        XCTAssertEqual(MCPApprovalPresentationPolicy.boundaryTitle, String(localized: "Host process"))
        XCTAssertTrue(MCPApprovalPresentationPolicy.launchExplanation.contains("Mac user permissions"))
        XCTAssertTrue(MCPApprovalPresentationPolicy.supportedFeatures.contains("unsupported"))
        XCTAssertFalse(MCPApprovalPresentationPolicy.boundaryTitle.contains("Workspace-bound"))
    }
}


extension MCPRuntimeTests {
    func testBuild292RouterExposesRegistersAndDirectlyRoutesMCPWithoutBuiltins() async throws {
        let f = try await fixture292()
        let provider = try await provider292(f)
        let router = AgentToolRouter(agent: nil, computer: nil, mcp: provider)
        XCTAssertEqual(try GGUFToolProtocol.promptMetadata(for: router.toolSpecs).names, provider.definitions.map(\.name))
        let runtime = try router.makeUnifiedRuntime()
        let definitions = await runtime.definitions
        XCTAssertEqual(definitions.map(\.name), provider.definitions.map(\.name))
        let result = try await router.dispatch(ToolCall(function: .init(name: try XCTUnwrap(definitions.first?.name), arguments: ["value": .string("direct")])))
        XCTAssertEqual(result, "direct")
    }

    func testBuild292LaterDiscoveryFailureJoinsEveryPreviouslyLaunchedServer() async throws {
        let f = try await fixture292()
        let servers: [[String: Any]] = [
            ["name": "one", "executable": "server.py", "arguments": ["helpers"]],
            ["name": "two", "executable": "server.py", "arguments": ["version"]]]
        try JSONSerialization.data(withJSONObject: ["servers": servers]).write(to: f.root.appendingPathComponent(".llmini/mcp.json"))
        defer { try? FileManager.default.removeItem(at: f.root) }
        do {
            _ = try await MCPToolProvider.load(policy: f.policy, requestLaunchApproval: { _, _ in true },
                requestToolApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
            XCTFail("Unsupported second server must fail discovery")
        } catch let error as MCPRuntimeError { guard case .protocolError = error else { XCTFail("Unexpected error"); return } }
        let pids = try f.events().filter { ["start", "helper"].contains($0["event"] as? String ?? "") }.compactMap { $0["pid"] as? Int32 }
        XCTAssertEqual(pids.count, 3)
        for pid in pids { XCTAssertNil(MCPProcessTree.identity(of: pid)) }
    }
}


extension MCPRuntimeTests {
    func testBuild292QueuedClientTimeoutNeverClosesAnotherRequestsTransport() async throws {
        let f = try await fixture292()
        let transport = try await transport292(f)
        let activeClient = MCPClient(transport: transport, requestTimeout: .seconds(3))
        let queuedClient = MCPClient(transport: transport, requestTimeout: .milliseconds(100))
        let active = Task { try await activeClient.callTool(name: "echo", arguments: ["value": .string("gate")]) }
        try await wait292 { try f.events().contains { $0["event"] as? String == "gate_ready" } }
        do {
            _ = try await queuedClient.callTool(name: "echo", arguments: ["value": .string("queued")])
            XCTFail("Queued request did not time out")
        } catch let error as MCPRuntimeError { XCTAssertEqual(error, .timedOut) }
        try Data().write(to: f.root.appendingPathComponent("release"))
        let first = try await active.value
        XCTAssertEqual(first, "gate")
        let next = try await activeClient.callTool(name: "echo", arguments: ["value": .string("third")])
        XCTAssertEqual(next, "third")
        XCTAssertFalse(try f.events().contains { String(describing: $0["params"]).contains("queued") })
    }
}


extension MCPRuntimeTests {
    func testBuild292JoinedShutdownFindsHelpersAfterTheirServerHasAlreadyExited() async throws {
        let f = try await fixture292(mode: "exit_helpers")
        let provider = try await provider292(f)
        let route = try XCTUnwrap(provider.routes.values.first)
        let result = try await provider.execute(.init(name: route.exposedName, arguments: [:]), context: .init(taskID: UUID()))
        XCTAssertTrue(result.succeeded)
        let events = try f.events()
        let server = try XCTUnwrap(events.first { $0["event"] as? String == "start" }?["pid"] as? Int32)
        let helper = try XCTUnwrap(events.first { $0["event"] as? String == "helper" }?["pid"] as? Int32)
        let exited = await waitForExit(server, timeout: .seconds(2))
        XCTAssertTrue(exited); XCTAssertNotNil(MCPProcessTree.identity(of: helper))
        try await provider.finishRun()
        XCTAssertNil(MCPProcessTree.identity(of: helper))
    }
}


extension MCPRuntimeTests {
    func testBuild292NestedSchemaConstraintsReachBothToolFormatsAndTheRealServer() async throws {
        let f = try await fixture292(mode: "schema")
        let provider = try await provider292(f)
        let router = AgentToolRouter(agent: nil, computer: nil, mcp: provider)
        let spec = JSONValue.from(try XCTUnwrap(router.toolSpecs.first))
        let object = try XCTUnwrap(spec.anyValue as? [String: Any])
        let function = try XCTUnwrap(object["function"] as? [String: Any])
        let schema = try XCTUnwrap(function["parameters"] as? [String: Any])
        XCTAssertEqual(schema["additionalProperties"] as? Bool, false)
        let properties = try XCTUnwrap(schema["properties"] as? [String: [String: Any]])
        XCTAssertEqual(properties["config"]?["required"] as? [String], ["nestedRequired"])
        XCTAssertEqual(properties["count"]?["enum"] as? [Int], [1, 3])
        XCTAssertEqual(properties["count"]?["maximum"] as? Int, 3)
        XCTAssertEqual((properties["value"]?["oneOf"] as? [Any])?.count, 2)
        let gguf = try GGUFToolProtocol.promptMetadata(for: router.toolSpecs)
        XCTAssertEqual(try JSONDecoder().decode(JSONValue.self, from: Data(gguf.schemaJSON.utf8)), .array([spec]))
        let runtime = try router.makeUnifiedRuntime()
        let result = await runtime.execute(.init(name: try XCTUnwrap(provider.definitions.first?.name), arguments: [
            "value": .string("alpha"), "count": .int(3), "config": .object(["nestedRequired": .string("kept")])]),
            context: .init(taskID: UUID(), workspaceRoot: f.root, permissionProfile: [.networkAccess]))
        XCTAssertTrue(result.succeeded); XCTAssertEqual(result.content, "schema-valid")
        let arguments = try XCTUnwrap(f.events().first { $0["method"] as? String == "tools/call" }?["params"] as? [String: Any])
        XCTAssertEqual((arguments["arguments"] as? [String: Any])?["count"] as? Int, 3)
    }
}


extension MCPRuntimeTests {
    func testBuild292MalformedToolResultsNeverBecomeSuccessfulOrReplay() async throws {
        for fault in ["missing_content", "bad_content", "bad_is_error", "bad_structured", "bad_block", "bad_text"] {
            let f = try await fixture292()
            let provider = try await provider292(f)
            let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
            let result = await runtime.execute(.init(name: try XCTUnwrap(provider.definitions.first?.name),
                arguments: ["value": .string(fault)]),
                context: .init(taskID: UUID(), workspaceRoot: f.root, permissionProfile: [.networkAccess]), maximumAttempts: 3)
            XCTAssertFalse(result.succeeded, fault); XCTAssertEqual(result.attempt, 1)
            XCTAssertTrue(result.content.contains("MCP"), fault)
            XCTAssertEqual(try f.events().filter { $0["method"] as? String == "tools/call" }.count, 1)
        }
    }
}


extension MCPRuntimeTests {
    func testBuild292IdleServerPingIsAnsweredBeforeAnyLaterClientRequest() async throws {
        let f = try await fixture292(mode: "idle_ping")
        let provider = try await provider292(f)
        // Do not send a client request to drive the reader. This represents
        // idle time while the user considers the next mandatory approval.
        try await wait292 { try f.events().contains { $0["event"] as? String == "idle_reply" } }
        XCTAssertFalse(try f.events().contains { $0["event"] as? String == "idle_timeout" })
        let reply = try XCTUnwrap(f.events().first { $0["event"] as? String == "idle_reply" }?["response"] as? [String: Any])
        XCTAssertEqual(reply["id"] as? String, "idle-ping")
        XCTAssertNotNil(reply["result"] as? [String: Any])
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let result = await runtime.execute(.init(name: try XCTUnwrap(provider.definitions.first?.name),
            arguments: ["value": .string("after-idle")]),
            context: .init(taskID: UUID(), workspaceRoot: f.root, permissionProfile: [.networkAccess]))
        XCTAssertTrue(result.succeeded); XCTAssertEqual(result.content, "after-idle")
        try await provider.finishRun()
        for event in try f.events() where event["event"] as? String == "start" {
            XCTAssertNil(MCPProcessTree.identity(of: try XCTUnwrap(event["pid"] as? Int32)))
        }
    }
}


extension MCPRuntimeTests {
    func testBuild292LateCancellationOfCompletedRequestCannotCloseTheNextOwner() async throws {
        let f = try await fixture292()
        let transport = try await transport292(f)
        _ = try await transport.request(method: "probe", params: probe292("first"))
        let next = Task { try await transport.request(method: "probe", params: probe292("gate")) }
        try await wait292 { try f.events().contains { $0["event"] as? String == "gate_ready" } }
        // Deliver the same actor message scheduled by the old owner's
        // cancellation handler, deterministically after ownership changed.
        await transport.cancelRequest(identifier: 1)
        try Data().write(to: f.root.appendingPathComponent("release"))
        _ = try await next.value
        _ = try await transport.request(method: "probe", params: probe292("third"))
        XCTAssertEqual(try f.events().filter { $0["method"] as? String == "probe" }.count, 3)
    }
}


extension MCPRuntimeTests {
    func testBuild292ManyIdleServersDoNotStarveCooperativeTasksAndAllJoin() async throws {
        var providers: [MCPToolProvider] = []
        for _ in 0..<12 {
            let f = try await fixture292()
            providers.append(try await provider292(f))
        }
        let start = ContinuousClock.now
        let unrelated = await Task.detached { 42 }.value
        XCTAssertEqual(unrelated, 42)
        XCTAssertLessThan(start.duration(to: .now), .seconds(1))
        for provider in providers { try await provider.finishRun() }
    }
}


extension MCPRuntimeTests {
    func testBuild292MCPUIIsTranslatedInEveryShippedLanguage() throws {
        let file = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("LLMini/Localizable.xcstrings")
        let catalog = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any])
        let strings = try XCTUnwrap(catalog["strings"] as? [String: [String: Any]])
        let keys = [
            "MCP servers", "Not started", "Starting…", "Ready · Tools: %lld", "Failed: %@",
            "Open mcp.json", "Create mcp.json",
            "No MCP servers configured.", "Could not open mcp.json.", "Could not create mcp.json.",
            "This MCP server offers no tools.",
            "Host process",
            "Controlled working folder and environment",
            "The server runs as a host process with your Mac user permissions. The project is its working folder, and LLMmini supplies a controlled environment. This approval applies to this launch only.",
            "LLMmini supports MCP stdio tools with text, images or structured results. Server-initiated sampling and other client features are unsupported.",
            "This MCP result contains content LLMmini cannot display. Text, images and structured results are supported.",
            "Additional MCP content blocks were omitted.",
            "The MCP server's additional client request was declined because that feature is unsupported.",

        ]
        let locales: Set<String> = ["en", "ru", "uk", "de", "fr", "es", "it", "pt-BR", "pl", "nl",
            "hi", "id", "ja", "ko", "th", "tr", "vi", "zh-Hans", "zh-Hant"]
        for key in keys {
            let localizations = try XCTUnwrap(strings[key]?["localizations"] as? [String: [String: Any]])
            XCTAssertEqual(Set(localizations.keys), locales)
            for (locale, entry) in localizations {
                let unit = try XCTUnwrap(entry["stringUnit"] as? [String: String])
                XCTAssertEqual(unit["state"], "translated"); XCTAssertFalse(unit["value", default: ""].isEmpty)
                if locale != "en" { XCTAssertNotEqual(unit["value"], key) }
            }
        }
    }
}

extension MCPRuntimeTests {
    func testBuild292TwoRealServersKeepDuplicateNamesSeparateFromBuiltinTools() async throws {
        let f = try await fixture292()
        let servers: [[String: Any]] = [
            ["name": "one", "executable": "server.py", "arguments": ["names"]],
            ["name": "two", "executable": "server.py", "arguments": ["names"]]]
        try JSONSerialization.data(withJSONObject: ["servers": servers]).write(to: f.root.appendingPathComponent(".llmini/mcp.json"))
        let launches = Counter292(), approvals = Counter292(), builtinCalls = Counter292()
        let provider = try await MCPToolProvider.load(policy: f.policy,
            requestLaunchApproval: { _, _ in await launches.add(); return true },
            requestToolApproval: { _, _ in await approvals.add(); return true }, onEvent: { _, _, _, _ in })
        let tools = try XCTUnwrap(provider)
        addTeardownBlock { try? await tools.finishRun(); try? FileManager.default.removeItem(at: f.root) }
        let builtin = AgentRuntime.ClosureToolProvider(definitions: [.init(name: "read_file", description: "Fixture builtin", permission: .readOnly)]) { _, _ in
            await builtinCalls.add(); return .success("builtin")
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [builtin, tools])
        XCTAssertEqual(Set(tools.definitions.map(\.name)).count, 8)
        let context = AgentRuntime.ToolExecutionContext(taskID: UUID(), workspaceRoot: f.root, permissionProfile: [.readOnly, .networkAccess])
        for server in ["one", "two"] {
            let result = await runtime.execute(.init(name: MCPToolProvider.exposedName(serverName: server, originalName: "read_file"),
                arguments: ["value": .string(server)]), context: context)
            XCTAssertTrue(result.succeeded); XCTAssertEqual(result.content, server)
        }
        let result = await runtime.execute(.init(name: "read_file", arguments: [:]), context: context)
        XCTAssertEqual(result.content, "builtin")
        let launchCount = await launches.count, approvalCount = await approvals.count, builtinCount = await builtinCalls.count
        XCTAssertEqual(launchCount, 2); XCTAssertEqual(approvalCount, 2); XCTAssertEqual(builtinCount, 1)
        XCTAssertEqual(try f.events().filter { $0["method"] as? String == "tools/call" }.count, 2)
        try await tools.finishRun()
        for event in try f.events() where event["event"] as? String == "start" {
            XCTAssertNil(MCPProcessTree.identity(of: try XCTUnwrap(event["pid"] as? Int32)))
        }
    }
}


extension MCPRuntimeTests {
    func testBuild292WireNumbersZeroAndOneRemainDistinctFromBooleansAndNull() async throws {
        let f = try await fixture292()
        let transport = try await transport292(f)
        let client = MCPClient(transport: transport, requestTimeout: .seconds(3))
        try await client.initialize()
        let result = try await client.callTool(name: "echo", arguments: ["value": .string("number_result")])
        XCTAssertEqual(try JSONDecoder().decode(JSONValue.self, from: Data(result.utf8)), .object([
            "zero": .int(0), "one": .int(1), "enabled": .bool(true), "empty": .null]))
    }
}


extension MCPRuntimeTests {
    private actor Review3Events {
        var texts: [String] = []
        func append(_ text: String) { texts.append(text) }
    }

    func testReview3ToolResultsStayEnglishWithRussianDisplayLocale() async throws {
        let locale = Locale(identifier: "ru_RU")
        let name = MCPToolProvider.exposedName(serverName: "fixture", originalName: "echo")
        // A separate isolated Russian host also runs this test, before
        // Foundation/Bundle cache language. The ordinary suite stays runnable.
        if UserDefaults.standard.stringArray(forKey: "AppleLanguages")?.first == "ru" {
            XCTAssertEqual(Bundle.main.preferredLocalizations.first, "ru")
            XCTAssertEqual(String(localized: "Host process"), "Процесс на Mac")
        }
        let f = try await fixture292()
        let transport = try await transport292(f)
        let client = MCPClient(transport: transport, requestTimeout: .seconds(3))
        try await client.initialize()
        for (fault, english) in [("mixed_result", MCPToolResultText.unsupportedContent),
                                  ("many_blocks", MCPToolResultText.omittedContent),
                                  ("server_unsupported", MCPToolResultText.declinedClientRequest)] {
            let result = try await client.callToolResult(name: "echo", arguments: ["value": .string(fault)])
            XCTAssertTrue(result.text.contains(english))
            let display = MCPToolResultText.display(result.text, toolName: name, locale: locale)
            XCTAssertNotEqual(display, result.text, "Russian display must be active")
            XCTAssertFalse(display.contains(english))
            XCTAssertTrue(display.unicodeScalars.contains { (0x0400...0x04FF).contains($0.value) })
            XCTAssertFalse(result.text.unicodeScalars.contains { (0x0400...0x04FF).contains($0.value) })
            XCTAssertEqual(MCPToolResultText.display(result.text, toolName: "read_file", locale: locale), result.text)
        }
        let empty = try await fixture292(mode: "no_tools")
        addTeardownBlock { try? FileManager.default.removeItem(at: empty.root) }
        let events = Review3Events()
        let provider = try await MCPToolProvider.load(policy: empty.policy,
            requestLaunchApproval: { _, _ in true }, requestToolApproval: { _, _ in true },
            onEvent: { _, _, text, _ in await events.append(text) })
        XCTAssertNil(provider)
        let notices = await events.texts
        XCTAssertEqual(notices, [MCPToolResultText.noTools], "Stored notices must stay English for later compaction")
        XCTAssertEqual(MCPToolResultText.display(MCPToolResultText.noTools, toolName: "mcp", locale: locale),
            "Этот сервер MCP не предоставляет инструментов.")
        let unexpected = NSError(domain: "FixtureIO", code: 7, userInfo: [NSLocalizedDescriptionKey: "Ошибка ввода"])
        XCTAssertEqual(MCPToolResultText.diagnostic(unexpected), "MCP operation failed (FixtureIO, code 7).")
        XCTAssertEqual(MCPToolResultText.diagnostic(MCPRuntimeError.toolFailure("Ответ сервера")), "MCP tool failed: Ответ сервера")
    }
}


extension MCPRuntimeTests {
    func testReview3PublishedStdioVersionsNegotiateAndCallWithoutChangingCapabilities() async throws {
        for version in ["2024-11-05", "2025-03-26", "2025-06-18"] {
            let f = try await fixture292(mode: "version_" + version)
            let transport = try await transport292(f)
            let client = MCPClient(transport: transport, requestTimeout: .seconds(3))
            try await client.initialize()
            let tools = try await client.listTools()
            XCTAssertEqual(tools.map(\.name), ["echo"])
            let text = try await client.callTool(name: "echo", arguments: ["value": .string(version)])
            XCTAssertEqual(text, version)
            let request = try XCTUnwrap(f.events().first { $0["method"] as? String == "initialize" }?["params"] as? [String: Any])
            XCTAssertEqual(request["protocolVersion"] as? String, "2025-06-18", "The client still proposes its preferred version")
        }
        for mode in ["version", "bad_capabilities_2025-03-26", "no_tools_2024-11-05"] {
            let f = try await fixture292(mode: mode)
            let transport = try await transport292(f)
            let client = MCPClient(transport: transport, requestTimeout: .seconds(3))
            if mode.hasPrefix("no_tools") {
                try await client.initialize()
                let tools = try await client.listTools()
                XCTAssertTrue(tools.isEmpty)
                XCTAssertFalse(try f.events().contains { $0["method"] as? String == "tools/list" })
            } else {
                do { try await client.initialize(); XCTFail("Invalid negotiation succeeded") }
                catch let error as MCPRuntimeError {
                    guard case .protocolError = error else { return XCTFail("Expected protocol error: \(error)") }
                    if mode == "version" {
                        for version in MCPClient.supportedProtocolVersions { XCTAssertTrue(error.localizedDescription.contains(version)) }
                    }
                }
                XCTAssertFalse(try f.events().contains { $0["method"] as? String == "tools/list" })
                XCTAssertFalse(try f.events().contains { $0["method"] as? String == "notifications/initialized" })
            }
        }
    }
}

extension MCPRuntimeTests {
    @MainActor func testBuild293MCPPreferencesAreProjectScopedAndNeverRewriteConfiguration() async throws {
        let f = try await fixture292()
        defer { try? FileManager.default.removeItem(at: f.root) }
        let file = f.root.appendingPathComponent(".llmini/mcp.json")
        let bytes = Data(#"{"unknown":"preserve spacing", "servers":[{"name":"fixture","executable":"missing","enabled":false,"env":{"SECRET":"never-show-this"}}]}"#.utf8)
        try bytes.write(to: file)
        let snapshot = try MCPServerPolicy.readConfiguration(policy: f.policy)
        XCTAssertEqual(snapshot.servers.count, 1); XCTAssertFalse(snapshot.servers[0].enabled)
        let defaults = MemoryOnlyTestDefaults(), settings = MCPProjectSettings(defaults: nil)
        let persisted = MCPProjectSettings(defaults: defaults)
        persisted.setEnabled(true, server: "fixture", project: f.root)
        let reopened = MCPProjectSettings(defaults: defaults)
        XCTAssertTrue(reopened.enabled(snapshot.servers[0], project: f.root))
        XCTAssertFalse(settings.enabled(snapshot.servers[0], project: f.root))
        XCTAssertFalse(reopened.enabled(snapshot.servers[0], project: f.root.appendingPathComponent("other")))
        let off = try await MCPServerPolicy.load(policy: f.policy, enabledOverrides: ["fixture": false])
        XCTAssertTrue(off.isEmpty); XCTAssertTrue(try MCPServerPolicy.capabilityBindings(for: off).isEmpty)
        let sink = settings.reporter(project: f.root, revision: snapshot.revision, lane: UUID())
        do {
            _ = try await MCPServerPolicy.load(policy: f.policy, enabledOverrides: ["fixture": true], status: sink)
            XCTFail("An explicit ON must validate its executable")
        } catch {}
        if case .failed(let reason) = settings.state(server: "fixture", project: f.root, revision: snapshot.revision) {
            XCTAssertFalse(reason.isEmpty); XCTAssertFalse(reason.contains("never-show-this"))
        } else { XCTFail("Validation failure must be visible") }
        XCTAssertEqual(try Data(contentsOf: file), bytes)
        XCTAssertFalse(FileManager.default.fileExists(atPath: f.root.appendingPathComponent("mcp-events.jsonl").path))
        XCTAssertThrowsError(try f.policy.createFileExclusively(at: MCPServerPolicy.configurationPath, data: MCPServersSheet.example))
        XCTAssertEqual(try Data(contentsOf: file), bytes)
        let empty = f.root.appendingPathComponent("empty"); try FileManager.default.createDirectory(at: empty, withIntermediateDirectories: false)
        let emptyPolicy = WorkspacePathPolicy(rootURL: empty)
        XCTAssertFalse(try MCPServerPolicy.readConfiguration(policy: emptyPolicy).exists)
        try emptyPolicy.createFileExclusively(at: MCPServerPolicy.configurationPath, data: MCPServersSheet.example)
        XCTAssertFalse(try XCTUnwrap(MCPServerPolicy.readConfiguration(policy: emptyPolicy).servers.first).enabled)
    }

    @MainActor func testBuild293MCPStatusSessionsFenceLateCallbacksAndKeepOtherLanes() async {
        let settings = MCPProjectSettings(), root = TestFixtureDirectory.root, left = UUID(), right = UUID()
        let old = settings.reporter(project: root, revision: "one", lane: left)
        await old("fixture", .ready(1))
        let current = settings.reporter(project: root, revision: "one", lane: left)
        await current("fixture", .starting); await old("fixture", .notStarted)
        XCTAssertEqual(settings.state(server: "fixture", project: root, revision: "one"), .starting)
        await current("fixture", .failed("plain reason")); await current("fixture", .ready(2)); await current("fixture", .notStarted)
        XCTAssertEqual(settings.state(server: "fixture", project: root, revision: "one"), .failed("plain reason"))
        let other = settings.reporter(project: root, revision: "one", lane: right)
        await other("fixture", .ready(3))
        XCTAssertEqual(settings.state(server: "fixture", project: root, revision: "one"), .ready(3))
        await other("fixture", .notStarted)
        XCTAssertEqual(settings.state(server: "fixture", project: root, revision: "two"), .notStarted)
        XCTAssertEqual(settings.state(server: "fixture", project: root.appendingPathComponent("other"), revision: "one"), .notStarted)
    }

    @MainActor func testBuild293RealMCPStatusTracksDiscoveryErrorsIdleExitAndJoinedStop() async throws {
        for mode in ["normal", "idle_exit", "version", "no_tools"] {
            let f = try await fixture292(mode: mode)
            defer { try? FileManager.default.removeItem(at: f.root) }
            let settings = MCPProjectSettings(), snapshot = try MCPServerPolicy.readConfiguration(policy: f.policy)
            let sink = settings.reporter(project: f.root, revision: snapshot.revision, lane: UUID())
            func state() -> MCPServerState { settings.state(server: "fixture", project: f.root, revision: snapshot.revision) }
            let provider: MCPToolProvider?
            do {
                provider = try await MCPToolProvider.load(policy: f.policy, servers: [f.server],
                    requestLaunchApproval: { _, _ in true }, requestToolApproval: { _, _ in true }, onEvent: { _, _, _, _ in }, status: sink)
            } catch {
                XCTAssertEqual(mode, "version")
                if case .failed = state() {} else { XCTFail("Discovery failure must be visible") }
                continue
            }
            if mode == "no_tools" { XCTAssertNil(provider); XCTAssertEqual(state(), .notStarted); continue }
            let active = try XCTUnwrap(provider)
            addTeardownBlock { try? await active.finishRun() }
            XCTAssertEqual(state(), .ready(1))
            if mode == "normal" {
                let client = try XCTUnwrap(active.routes.values.first?.client)
                for fault in ["rpc_error", "tool_error"] {
                    do { _ = try await client.callTool(name: "echo", arguments: ["value": .string(fault)]); XCTFail("Fixture must fail this operation") } catch {}
                    XCTAssertEqual(state(), .ready(1), "An operation error leaves a healthy server ready")
                }
                let text = try await client.callTool(name: "echo", arguments: ["value": .string("after-error")])
                XCTAssertEqual(text, "after-error")
            } else {
                for _ in 0..<100 {
                    if case .failed = state() { break }
                    try await Task.sleep(for: .milliseconds(10))
                }
                if case .failed(let reason) = state() { XCTAssertTrue(reason.contains("stdout")) }
                else { XCTFail("Idle receive failure must be visible without another request") }
            }
            try await active.finishRun()
            if mode == "normal" { XCTAssertEqual(state(), .notStarted) }
            else { if case .failed = state() {} else { XCTFail("Joined cleanup must retain the failure") } }
            for event in try f.events() where event["event"] as? String == "start" {
                if let pid = event["pid"] as? Int32 { XCTAssertNil(MCPProcessTree.identity(of: pid)) }
            }
        }
    }
}

extension MCPRuntimeTests {
    @MainActor func testBuild293CleanupStatusBelongsOnlyToTheServerWhoseJoinFailed() async throws {
        actor Joined: MCPTransport {
            let fail: Bool
            init(fail: Bool) { self.fail = fail }
            func request(method: String, params: JSONValue?) async throws -> JSONValue { .null }
            func notify(method: String, params: JSONValue?) async throws {}
            func close() async {}
            func closeAndWaitForTermination() async throws { if fail { throw MCPRuntimeError.serverUnavailable("fixture join failure") } }
        }
        let settings = MCPProjectSettings(), root = TestFixtureDirectory.root
        let sink = settings.reporter(project: root, revision: "fixture", lane: UUID())
        await sink("one", .ready(1)); await sink("two", .ready(1))
        let provider = MCPToolProvider(routes: [:], ownedTransports: [Joined(fail: true), Joined(fail: false)],
            requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in }, status: sink, statusNames: ["one", "two"])
        do { try await provider.finishRun(); XCTFail("Join failure must propagate") } catch {}
        if case .failed = settings.state(server: "one", project: root, revision: "fixture") {} else { XCTFail("The failed join must be visible") }
        XCTAssertEqual(settings.state(server: "two", project: root, revision: "fixture"), .notStarted)
    }
}


extension MCPRuntimeTests {
    func testAuditA206FatalReceiveClosesServerWithoutProviderFinalization() async throws {
        let f = try await fixture292()
        let script = f.root.appendingPathComponent("server.py")
        try Data("""
            #!/usr/bin/python3
            import os,time,sys
            with open('fatal.pid','w') as f: f.write(str(os.getpid()))
            sys.stdin.readline()
            print('not JSON',flush=True)
            time.sleep(60)
            """.utf8).write(to: script)
        let fresh = try await MCPServerPolicy.load(policy: f.policy)
        let transport = try await MCPStdioTransport(server: XCTUnwrap(fresh.first), policy: f.policy)
        addTeardownBlock { try? await transport.closeAndWaitForTermination(); try? FileManager.default.removeItem(at: f.root) }
        do { _ = try await transport.request(method: "initialize", params: nil); XCTFail("Malformed response accepted") } catch {}
        let pid = try XCTUnwrap(Int32(try String(contentsOf: f.root.appendingPathComponent("fatal.pid"), encoding: .utf8)))
        for _ in 0..<400 where MCPProcessTree.identity(of: pid) != nil { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertNil(MCPProcessTree.identity(of: pid), "Fatal receive must initiate joined cleanup immediately")
        try await transport.closeAndWaitForTermination()
    }

    func testAuditA202FastLauncherCannotLeaveDetachedHelper() async throws {
        let f = try await fixture292()
        let script = f.root.appendingPathComponent("server.py")
        try Data("""
            #!/usr/bin/python3
            import os,time
            if os.fork(): os._exit(0)
            os.setsid()
            if os.fork(): os._exit(0)
            with open('fast.pid','w') as f: f.write(str(os.getpid()))
            os.close(0); os.close(1)
            time.sleep(60)
            """.utf8).write(to: script)
        let fresh = try await MCPServerPolicy.load(policy: f.policy)
        let transport = try await MCPStdioTransport(server: XCTUnwrap(fresh.first), policy: f.policy)
        addTeardownBlock { try? await transport.closeAndWaitForTermination(); try? FileManager.default.removeItem(at: f.root) }
        for _ in 0..<200 where !FileManager.default.fileExists(atPath: f.root.appendingPathComponent("fast.pid").path) { try await Task.sleep(for: .milliseconds(10)) }
        let pid = try XCTUnwrap(Int32(try String(contentsOf: f.root.appendingPathComponent("fast.pid"), encoding: .utf8)))
        let identity = try XCTUnwrap(TerminalBackgroundProcesses.Identity.capture(pid))
        ProcessLifecycleEvidence.snapshot(name: #function, phase: "active")
        defer { if identity.matches() { Darwin.kill(pid, SIGKILL) } }
        try await transport.closeAndWaitForTermination()
        XCTAssertFalse(identity.matches(), "A departed launcher cannot discard its child's ownership")
        if identity.matches() { Darwin.kill(pid, SIGKILL) }
    }
}


extension MCPRuntimeTests {
    func testAuditA206DiscoveredServerFailureJoinsHelperAndRPCErrorRemainsUsable() async throws {
        let f = try await fixture292(mode: "helpers")
        let transport = try await transport292(f), client = MCPClient(transport: transport, requestTimeout: .seconds(3))
        try await client.initialize(); _ = try await client.listTools()
        do { _ = try await client.callTool(name: "echo", arguments: ["value": .string("rpc_error")]); XCTFail("RPC error succeeded") } catch {}
        let healthy = try await client.callTool(name: "echo", arguments: ["value": .string("still-live")])
        XCTAssertEqual(healthy, "still-live")
        let pids = try f.events().filter { ["start", "helper"].contains($0["event"] as? String ?? "") }.compactMap { $0["pid"] as? Int32 }
        ProcessLifecycleEvidence.snapshot(name: #function, phase: "active")
        do { _ = try await client.callTool(name: "echo", arguments: ["value": .string("malformed")]); XCTFail("Malformed wire succeeded") } catch {}
        for _ in 0..<900 where pids.contains(where: { MCPProcessTree.identity(of: $0) != nil }) { try await Task.sleep(for: .milliseconds(10)) }
        for pid in pids { XCTAssertNil(MCPProcessTree.identity(of: pid)) }
        try await transport.closeAndWaitForTermination()
    }
}


extension MCPRuntimeTests {
    @MainActor func testP2HBadSchemaReportsServerAndToolWhileHealthyServerRemainsUsable() async throws {
        let f = try await fixture292()
        defer { try? FileManager.default.removeItem(at: f.root) }
        let servers: [[String: Any]] = [
            ["name": "bad", "executable": "server.py", "arguments": ["invalid_schema"]],
            ["name": "good", "executable": "server.py", "arguments": ["normal"]]]
        try JSONSerialization.data(withJSONObject: ["servers": servers])
            .write(to: f.root.appendingPathComponent(".llmini/mcp.json"))
        let validated = try await MCPServerPolicy.load(policy: f.policy)
        let settings = MCPProjectSettings()
        let sink = settings.reporter(project: f.root, revision: "p2h", lane: UUID())
        let provider = try await MCPToolProvider.load(policy: f.policy, servers: validated,
            requestLaunchApproval: { _, _ in true }, requestToolApproval: { _, _ in true },
            onEvent: { _, _, _, _ in }, status: sink)
        let active = try XCTUnwrap(provider)
        addTeardownBlock { try? await active.finishRun() }
        XCTAssertEqual(active.definitions.map(\.name), ["mcp__good__echo"])
        if case .failed(let detail) = settings.state(server: "bad", project: f.root, revision: "p2h") {
            XCTAssertTrue(detail.contains("bad")); XCTAssertTrue(detail.contains("echo")); XCTAssertTrue(detail.contains("schema"))
        } else { XCTFail("The bad server needs a specific schema diagnostic") }
        XCTAssertEqual(settings.state(server: "good", project: f.root, revision: "p2h"), .ready(1))
        let client = try XCTUnwrap(active.routes.values.first?.client)
        let text = try await client.callTool(name: "echo", arguments: ["value": .string("still works")])
        XCTAssertEqual(text, "still works")
        try await active.finishRun()
        for event in try f.events() where event["event"] as? String == "start" {
            if let pid = event["pid"] as? Int32 { XCTAssertNil(MCPProcessTree.identity(of: pid)) }
        }
    }
}


extension MCPRuntimeTests {
    func testP2HActualSchemaJSONRenderFailureIdentifiesServerAndTool() throws {
        let schema: JSONValue = .object(["type": .string("object"), "properties": .object([:]),
            "default": .double(.nan)])
        XCTAssertThrowsError(try MCPToolProvider.makeRoute(serverName: "broken-renderer",
            descriptor: .init(name: "unrenderable", description: "", inputSchema: schema),
            client: MCPClient(transport: FakeTransport()))) { error in
                let detail = MCPToolResultText.diagnostic(error)
                XCTAssertTrue(detail.contains("broken-renderer"))
                XCTAssertTrue(detail.contains("unrenderable"))
                XCTAssertTrue(detail.contains("schema cannot be rendered"))
            }
    }
}


extension MCPRuntimeTests {
    func testP10DDiscardedServerMessagesKeepLongEnvelopeFields() async throws {
        for fault in ["oversized_long_method", "oversized_long_method_request", "oversized_long_id"] {
            let f = try await fixture292()
            let transport = try await transport292(f)
            let client = MCPClient(transport: transport, requestTimeout: .seconds(5))
            try await client.initialize()
            do {
                let result = try await client.callTool(name: "echo", arguments: ["value": .string(fault)])
                XCTAssertEqual(result, "after-large-server-message", fault)
                let after = try await client.callTool(name: "echo", arguments: ["value": .string("still-live")])
                XCTAssertEqual(after, "still-live")
                if fault != "oversized_long_method" {
                    let reply = try XCTUnwrap(f.events().first { $0["event"] as? String == "server_reply" }?["response"] as? [String: Any])
                    XCTAssertEqual(reply["id"] as? String, fault == "oversized_long_id" ? String(repeating: "s", count: 2048) : "large-request")
                    XCTAssertEqual((reply["error"] as? [String: Any])?["code"] as? Int, -32600)
                }
            } catch { XCTFail("\(fault): \(error)") }
            try await transport.closeAndWaitForTermination()
        }
    }

    func testP10DDiscardedEscapedPayloadAndByteSplitUnicodeTailKeepStreamAligned() async throws {
        let f = try await fixture292()
        let transport = try await transport292(f)
        let client = MCPClient(transport: transport, requestTimeout: .seconds(10))
        try await client.initialize()
        do {
            _ = try await client.callTool(name: "echo", arguments: ["value": .string("oversized_escaped_tail")])
            XCTFail("Oversized response succeeded")
        } catch { XCTAssertEqual(error as? MCPRuntimeError, .outputTooLarge) }
        let after = try await client.callTool(name: "echo", arguments: ["value": .string("after-escaped-frame")])
        XCTAssertEqual(after, "after-escaped-frame")
    }

    private final class P10DTransportFailures: @unchecked Sendable {
        private let lock = NSLock()
        private var recorded: [String] = []
        func record(_ value: String) { lock.lock(); defer { lock.unlock() }; recorded.append(value) }
        var values: [String] { lock.lock(); defer { lock.unlock() }; return recorded }
    }

    func testP10DOversizedOutgoingRequestDoesNotClaimAResponseWasDiscarded() async throws {
        let f = try await fixture292()
        let failures = P10DTransportFailures()
        let transport = try await MCPStdioTransport(server: f.server, policy: f.policy,
            onFailure: { failures.record($0) })
        addTeardownBlock { try? await transport.closeAndWaitForTermination(); try? FileManager.default.removeItem(at: f.root) }
        let client = MCPClient(transport: transport, requestTimeout: .seconds(3))
        try await client.initialize()
        do {
            _ = try await client.callTool(name: "echo", arguments: ["value": .string(String(repeating: "x", count: MCPStdioTransport.maximumRequestBytes))])
            XCTFail("Oversized request succeeded")
        } catch {
            let detail = MCPToolResultText.diagnostic(error)
            XCTAssertTrue(detail.contains("request"), detail)
            XCTAssertTrue(detail.contains("not sent"), detail)
            XCTAssertFalse(detail.contains("response was discarded"), detail)
        }
        XCTAssertTrue(failures.values.isEmpty, "A local send rejection must not mark the live server failed")
        let after = try await client.callTool(name: "echo", arguments: ["value": .string("after-rejected-request")])
        XCTAssertEqual(after, "after-rejected-request")
        XCTAssertEqual(try f.events().filter { $0["method"] as? String == "tools/call" }.count, 1)
    }
}

extension MCPRuntimeTests {
    private func p10DImageBlock(width: Int, height: Int = 1, frames: Int = 1,
                                bits: Int = 8, cmyk: Bool = false) throws -> [String: JSONValue] {
        let components = cmyk ? 4 : 1
        let rowBytes = width * components * bits / 8
        let pixels = Data(repeating: 0x55, count: rowBytes * height)
        let provider = try XCTUnwrap(CGDataProvider(data: pixels as CFData))
        let image = try XCTUnwrap(CGImage(width: width, height: height, bitsPerComponent: bits,
            bitsPerPixel: components * bits, bytesPerRow: rowBytes,
            space: cmyk ? CGColorSpaceCreateDeviceCMYK() : CGColorSpaceCreateDeviceGray(),
            bitmapInfo: CGBitmapInfo(rawValue: 0), provider: provider, decode: nil,
            shouldInterpolate: false, intent: .defaultIntent))
        let bytes = NSMutableData()
        let type = frames > 1 ? "com.compuserve.gif" : cmyk ? "public.tiff" : "public.png"
        let destination = try XCTUnwrap(CGImageDestinationCreateWithData(bytes, type as CFString, frames, nil))
        for _ in 0..<frames { CGImageDestinationAddImage(destination, image, nil) }
        XCTAssertTrue(CGImageDestinationFinalize(destination))
        return ["type": .string("image"), "data": .string((bytes as Data).base64EncodedString()),
                "mimeType": .string(frames > 1 ? "image/gif" : cmyk ? "image/tiff" : "image/png")]
    }

    func testP10DImagePreparationUsesExistingMetadataMemoryBounds() throws {
        for block in [try p10DImageBlock(width: AttachmentPolicy.maxImageDimension + 1),
                      try p10DImageBlock(width: 1, frames: AttachmentPolicy.maxImageFrames + 1)] {
            let (summary, image) = MCPImage.map(block, includeImage: true)
            XCTAssertNil(image, "MCP bypassed the attachment metadata safety boundary")
            XCTAssertTrue(summary.contains("memory budget"), summary)
            XCTAssertFalse(summary.contains("prepared as"), summary)
        }
    }

    func testP10DImagePreparationHandlesAnimationCMYK16BitAndDeclaredMimeMismatch() throws {
        for block in [try p10DImageBlock(width: 8, frames: 2), try p10DImageBlock(width: 8, cmyk: true),
                      try p10DImageBlock(width: 8, bits: 16)] {
            var mismatched = block
            mismatched["mimeType"] = .string("image/jpeg")
            let (_, prepared) = MCPImage.map(mismatched, includeImage: true)
            let image = try XCTUnwrap(prepared)
            XCTAssertLessThanOrEqual(image.data.count, MCPImage.maximumPreparedBytes)
            XCTAssertLessThanOrEqual(image.width, MCPImage.maximumEdge)
            let source = try XCTUnwrap(CGImageSourceCreateWithData(image.data as CFData, nil))
            XCTAssertEqual(CGImageSourceGetCount(source), 1)
            XCTAssertEqual(CGImageSourceGetType(source) as String?, "public.jpeg")
            mismatched["mimeType"] = .string("text/plain")
            XCTAssertNil(MCPImage.map(mismatched, includeImage: true).1)
        }
    }

    @MainActor func testP10DFinishedContextDropsMCPImagesForEveryOutcome() {
        for _ in [RunSupervisor.Outcome.completed, .cancelled, .failed("fixture error")] {
            let context = ChatRunContext(thread: ChatThread())
            context.mcpImageObservation.append([MCPImage(data: Data([1]), width: 1, height: 1)], tool: "fixture")
            context.releaseFinishedRunCallbacks()
            XCTAssertTrue(context.mcpImageObservation.images.isEmpty)
            XCTAssertTrue(context.mcpImageObservation.sources.isEmpty)
        }
    }

    private actor P10DRestartGate {
        let entered: XCTestExpectation
        private var count = 0
        private var continuation: CheckedContinuation<Bool, Never>?
        private(set) var cancellations = 0
        init(entered: XCTestExpectation) { self.entered = entered }
        func approve() async -> Bool {
            count += 1
            if count != 2 { return true }
            return await withTaskCancellationHandler {
                await withCheckedContinuation {
                    if Task.isCancelled { $0.resume(returning: false) }
                    else { continuation = $0; entered.fulfill() }
                }
            } onCancel: { Task { await self.cancel() } }
        }
        private func cancel() { cancellations += 1; release(false) }
        func release(_ allowed: Bool = true) {
            let waiting = continuation; continuation = nil
            waiting?.resume(returning: allowed)
        }
    }

    func testP10DCancellingOneRestartCallerDoesNotCancelAnotherCaller() async throws {
        let f = try await fixture292()
        let entered = expectation(description: "restart approval entered")
        let gate = P10DRestartGate(entered: entered)
        let loaded = try await MCPToolProvider.load(policy: f.policy, servers: [f.server],
            requestLaunchApproval: { _, _ in await gate.approve() }, requestToolApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        let provider = try XCTUnwrap(loaded)
        addTeardownBlock { await gate.release(false); try? await provider.finishRun(); try? FileManager.default.removeItem(at: f.root) }
        let client = try XCTUnwrap(provider.routes.values.first?.client)
        do { _ = try await client.callTool(name: "echo", arguments: ["value": .string("exit_now")]); XCTFail("Server did not exit") } catch {}
        let underlying = await client.transport
        let transport = try XCTUnwrap(underlying as? MCPRestartableTransport)
        let cancelledSettled = expectation(description: "cancelled caller exits during the other caller's approval")
        let cancelled = Task {
            defer { cancelledSettled.fulfill() }
            try await transport.prepareForToolCall()
        }
        await fulfillment(of: [entered], timeout: 3)
        let joined = expectation(description: "second caller scheduled")
        let survivor = Task { joined.fulfill(); try await transport.prepareForToolCall() }
        await fulfillment(of: [joined], timeout: 1)
        // Give the second actor call a turn while the first is suspended in
        // approval; no server work can advance until the gate is released.
        try await Task.sleep(for: .milliseconds(50))
        cancelled.cancel()
        await fulfillment(of: [cancelledSettled], timeout: 1)
        await gate.release()
        do { try await cancelled.value; XCTFail("Cancelled caller succeeded") } catch is CancellationError {} catch { XCTFail("Expected cancellation: \(error)") }
        do { try await survivor.value } catch { XCTFail("Independent caller lost its shared restart: \(error)") }
        let cancellationCount = await gate.cancellations
        XCTAssertEqual(cancellationCount, 0)
        let result = try await client.callTool(name: "echo", arguments: ["value": .string("survivor")])
        XCTAssertEqual(result, "survivor")
        XCTAssertEqual(try f.events().filter { $0["event"] as? String == "start" }.count, 2)
    }

    func testP10DFinishRunCancelsPendingRestartApprovalWithoutLaunching() async throws {
        let f = try await fixture292()
        let entered = expectation(description: "restart approval entered")
        let gate = P10DRestartGate(entered: entered)
        let loaded = try await MCPToolProvider.load(policy: f.policy, servers: [f.server],
            requestLaunchApproval: { _, _ in await gate.approve() }, requestToolApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        let provider = try XCTUnwrap(loaded)
        addTeardownBlock { await gate.release(false); try? await provider.finishRun(); try? FileManager.default.removeItem(at: f.root) }
        let client = try XCTUnwrap(provider.routes.values.first?.client)
        do { _ = try await client.callTool(name: "echo", arguments: ["value": .string("exit_now")]); XCTFail("Server did not exit") } catch {}
        let underlying = await client.transport
        let transport = try XCTUnwrap(underlying as? MCPRestartableTransport)
        let pending = Task { try await transport.prepareForToolCall() }
        await fulfillment(of: [entered], timeout: 3)
        try await provider.finishRun()
        do { try await pending.value; XCTFail("Finished run restarted") } catch {}
        XCTAssertEqual(try f.events().filter { $0["event"] as? String == "start" }.count, 1)
        let available = await transport.isAvailable()
        XCTAssertFalse(available)
    }
}

extension MCPRuntimeTests {
    private actor P10DResultTransport: MCPTransport {
        let result: JSONValue
        init(_ result: JSONValue) { self.result = result }
        func request(method: String, params: JSONValue?) async throws -> JSONValue { result }
        func notify(method: String, params: JSONValue?) async throws {}
        func close() async {}
    }

    func testP10DStructuredProjectionCannotAmplifyIndentationPastTextBudget() async throws {
        try XCTSkipIf(addressSanitizerIsActive(), "384-level nesting exceeds the 512 KB concurrency thread stack only under ASan's inflated frames; normal and TSan runs cover it.")
        var nested = JSONValue.string("visible_leaf")
        for _ in 0..<384 { nested = .array([nested]) }
        let structured = JSONValue.object(["deep": nested])
        let compact = try JSONSerialization.data(withJSONObject: structured.anyValue)
        XCTAssertLessThan(compact.count, 1024)
        let client = MCPClient(transport: P10DResultTransport(.object([
            "content": .array([]), "structuredContent": structured])))
        let mapped = try await client.callToolResult(name: "fixture", arguments: [:])
        XCTAssertFalse(mapped.wasTruncated, "Sub-kilobyte data expanded beyond the tool text budget")
        XCTAssertTrue(mapped.text.contains("visible_leaf"))
        XCTAssertEqual(try JSONSerialization.data(withJSONObject: JSONSerialization.jsonObject(with: Data(mapped.text.utf8))), compact)
    }
}

extension MCPRuntimeTests {
    func testP10DDiscardScannerHandlesEveryByteSplitEscapesUnicodeDepthAndScalarIDs() throws {
        let nested = #"{"method":"fake","id":999,"value":[{"text":"quote\" slash\\ braces{}[] 😀"}]}"#
        let cases: [(String, JSONValue?, Bool, Bool)] = [
            (#"{"result":\#(nested),"\u0069d":7}"#, .int(7), true, false),
            (#"{"id":0,"result":\#(nested)}"#, .int(0), true, false),
            (#"{"id":1,"result":\#(nested)}"#, .int(1), true, false),
            (#"{"id":-4,"result":\#(nested)}"#, .int(-4), true, false),
            (#"{"id":null,"result":\#(nested)}"#, .null, true, false),
            (#"{"id":1.25,"result":\#(nested)}"#, .double(1.25), true, false),
            (#"{"params":\#(nested),"me\u0074hod":"pi\u006eg","id":"a\"\\\ud83d\ude00"}"#, .string("a\"\\😀"), true, true),
            (#"{"params":\#(nested),"method":"通知😀"}"#, nil, false, true),
        ]
        for (json, expectedID, hasID, isServerMessage) in cases {
            let data = Data((json + "\r").utf8)
            XCTAssertNotNil(try JSONSerialization.jsonObject(with: data))
            for split in 0...data.count {
                var scanner = MCPDiscardedEnvelope()
                scanner.consume(Data(data.prefix(split)))
                scanner.consume(Data(data.dropFirst(split)))
                XCTAssertEqual(scanner.identifier, expectedID, "split=\(split), \(json)")
                XCTAssertEqual(scanner.hasIdentifier, hasID)
                XCTAssertEqual(scanner.isServerMessage, isServerMessage)
            }
            var bytewise = MCPDiscardedEnvelope()
            for byte in data { bytewise.consume(Data([byte])) }
            XCTAssertEqual(bytewise.identifier, expectedID)
            XCTAssertEqual(bytewise.isServerMessage, isServerMessage)
        }
        let id = String(repeating: "x", count: MCPDiscardedEnvelope.maximumIdentifierTokenBytes + 1)
        var bounded = MCPDiscardedEnvelope()
        let data = Data((#"{"method":"\#(String(repeating: "m", count: 2048))","id":"\#(id)"}"#).utf8)
        for start in stride(from: 0, to: data.count, by: 17) {
            bounded.consume(Data(data[start..<min(start + 17, data.count)]))
        }
        XCTAssertTrue(bounded.hasIdentifier)
        XCTAssertTrue(bounded.isServerMessage)
        XCTAssertNil(bounded.identifier, "Unreplyable IDs must not retain an unbounded token")
        var scalar = MCPDiscardedEnvelope()
        scalar.consume(Data((#"{"id":\#(String(repeating: "1", count: 80))}"#).utf8))
        XCTAssertTrue(scalar.hasIdentifier)
        XCTAssertNil(scalar.identifier, "A truncated numeric prefix is not an identifier")
    }

    private actor P10DObservations {
        var observation = MCPImageObservation()
        func append(_ images: [MCPImage], source: String) { observation.append(images, tool: source) }
    }

    func testP10DParallelImageReceiptsShareTheObservationRetentionBudget() async {
        let receipts = P10DObservations()
        let image = MCPImage(data: Data(repeating: 1, count: MCPImage.maximumPreparedBytes), width: 1536, height: 1536)
        await withTaskGroup(of: Void.self) { group in
            for index in 0..<32 {
                group.addTask { await receipts.append(Array(repeating: image, count: 4), source: "tool_\(index)") }
            }
        }
        let observation = await receipts.observation
        XCTAssertEqual(observation.images.count, MCPImage.maximumCount)
        XCTAssertEqual(observation.sources.count, MCPImage.maximumCount)
        XCTAssertEqual(observation.images.reduce(0) { $0 + $1.data.count }, MCPImage.maximumCount * MCPImage.maximumPreparedBytes)
    }
}


extension MCPRuntimeTests {
    func testP10DDeepWireResultPreservesTypesAndRedactsImagesWithoutRecursion() async throws {
        try XCTSkipIf(addressSanitizerIsActive(), "384-level nesting exceeds the 512 KB concurrency thread stack only under ASan's inflated frames; normal and TSan runs cover it.")
        let f = try await fixture292()
        let transport = try await transport292(f)
        let client = MCPClient(transport: transport, requestTimeout: .seconds(3))
        try await client.initialize()
        let result = try await client.callToolResult(name: "echo", arguments: ["value": .string("deep_result")])
        XCTAssertFalse(result.wasTruncated)
        XCTAssertFalse(result.text.contains("PRIVATE_DEEP_BYTES"))
        var value: Any = try XCTUnwrap((JSONSerialization.jsonObject(with: Data(result.text.utf8)) as? [String: Any])?["deep"])
        for _ in 0..<384 { value = try XCTUnwrap((value as? [Any])?.first) }
        let leaf = try XCTUnwrap(value as? [String: Any])
        XCTAssertEqual(leaf["data"] as? String, "[image bytes omitted]")
        XCTAssertEqual(leaf["integer"] as? Int, 1)
        XCTAssertFalse(leaf["integer"] is NSNull)
        XCTAssertEqual(leaf["fraction"] as? Double, 1.25)
        XCTAssertEqual(leaf["enabled"] as? Bool, true)
        XCTAssertTrue(leaf["empty"] is NSNull)
    }
}

extension MCPRuntimeTests {
    func testP10DCompactionKeepsPendingMCPImagesWhenRestoringAnInlinedPage() throws {
        let page = Chat.Message.user("Page: fixture\nNative application observation")
        var ledger = ComputerInlineObservationLedger()
        ledger.prepare(page, sequence: 7, integratesIntoTool: false)
        var messages: [Chat.Message] = []
        ledger.materialize(into: &messages)
        let image = try XCTUnwrap(MCPImage.map(try p10DImageBlock(width: 8), includeImage: true).1)
        var pending = MCPImageObservation()
        pending.append([image], tool: "mcp__fixture__screenshot")
        let live = try XCTUnwrap(pending.merging(nil as Chat.Message?))
        let projection = ledger.compactionProjection(messages, currentSequence: 7, currentObservation: live)
        XCTAssertTrue(projection.messages.isEmpty)
        let restored = try XCTUnwrap(projection.currentObservation)
        XCTAssertEqual(restored.images.count, 1)
        XCTAssertTrue(restored.content.contains("mcp__fixture__screenshot"))
        XCTAssertTrue(restored.content.contains("Native application observation"))
    }
}


extension MCPRuntimeTests {
    private func p20CapturedTools() throws -> [String: [MCPToolDescriptor]] {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures/MCP/captured-tool-schemas.json")
        return try JSONDecoder().decode([String: [MCPToolDescriptor]].self, from: Data(contentsOf: url))
    }

    func testP20CapturedSchemasRegisterAtomicallyAndReachBothRenderersIntact() throws {
        let captured = try p20CapturedTools()
        XCTAssertEqual(captured.values.reduce(0) { $0 + $1.count }, 76)
        for (server, descriptors) in captured {
            var routes: [String: MCPToolProvider.Route] = [:]
            try MCPToolProvider.registerRoutes(descriptors, serverName: server, client: MCPClient(transport: FakeTransport()), routes: &routes)
            XCTAssertEqual(routes.count, descriptors.count, server)
            for descriptor in descriptors {
                let name = MCPToolProvider.exposedName(serverName: server, originalName: descriptor.name)
                let route = try XCTUnwrap(routes[name])
                let spec = try XCTUnwrap(JSONValue.from(route.spec).anyValue as? [String: Any])
                let function = try XCTUnwrap(spec["function"] as? [String: Any])
                XCTAssertEqual(JSONValue.from(try XCTUnwrap(function["parameters"])), descriptor.inputSchema, descriptor.name)
                let rendered = try ChatTemplateRenderer.render(template: "{{ schema | tojson }}", context: ["schema": ExternalAgentProtocol.sendable(descriptor.inputSchema)])
                XCTAssertEqual(try JSONDecoder().decode(JSONValue.self, from: Data(rendered.utf8)), descriptor.inputSchema)
            }
            let specs = routes.values.sorted { $0.exposedName < $1.exposedName }.map(\.spec)
            let metadata = try GGUFToolProtocol.promptMetadata(for: specs)
            let declarations = try GemmaToolProtocol.declarations(schemaJSON: metadata.schemaJSON)
            XCTAssertTrue(declarations.contains("declaration:"), server)
            if server == "git" { XCTAssertTrue(declarations.contains("NULL")) }
            if server == "sequential" { XCTAssertTrue(declarations.contains("BOOLEAN")); XCTAssertTrue(declarations.contains("STRING")) }
        }
    }

    @MainActor func testP20RealUnionAlternativesValidateBeforeApprovalAndRoundTripWithoutCoercion() async throws {
        let captured = try p20CapturedTools()
        let cases: [(String, String, [String: JSONValue], String, [JSONValue], [JSONValue])] = [
            ("git", "git_log", ["repo_path": .string("/fixture")], "start_timestamp", [.null, .string("yesterday")], [.int(1), .bool(false)]),
            ("playwright", "browser_emulate_media", [:], "media", [.null, .string("screen")], [.string("bogus"), .bool(false)]),
            ("sequential", "sequentialthinking", ["thought": .string("fixture"), "thoughtNumber": .int(1), "totalThoughts": .int(1)], "nextThoughtNeeded", [.bool(false), .string("false")], [.null, .int(0)])
        ]
        for (server, name, base, argument, accepted, rejected) in cases {
            let descriptor = try XCTUnwrap(captured[server]?.first { $0.name == name })
            let transport = FakeTransport()
            let route = try MCPToolProvider.makeRoute(serverName: server, descriptor: descriptor, client: MCPClient(transport: transport))
            var approvals = 0
            let provider = MCPToolProvider(routes: [route.exposedName: route], requestApproval: { _, _ in approvals += 1; return true }, onEvent: { _, _, _, _ in })
            let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
            for value in accepted {
                var arguments = base; arguments[argument] = value
                let result = await runtime.execute(.init(name: route.exposedName, arguments: arguments), context: .init(taskID: UUID(), permissionProfile: [.networkAccess]))
                XCTAssertTrue(result.succeeded, result.content)
            }
            for value in rejected {
                var arguments = base; arguments[argument] = value
                let result = await runtime.execute(.init(name: route.exposedName, arguments: arguments), context: .init(taskID: UUID(), permissionProfile: [.networkAccess]))
                XCTAssertFalse(result.succeeded, name)
            }
            XCTAssertEqual(approvals, accepted.count, name)
            let calls = await transport.calls
            XCTAssertEqual(calls.filter { $0 == "tools/call" }.count, accepted.count, name)
            let parameters = await transport.callParameters
            for (index, value) in accepted.enumerated() {
                var expected = base; expected[argument] = value
                XCTAssertEqual(parameters[index], .object(["name": .string(name), "arguments": .object(expected)]))
            }
        }
    }

    func testP20UnsupportedAndMalformedSchemasFailWithServerAndTool() {
        for property: JSONValue in [.object(["type": .array([])]), .object(["anyOf": .array([.object([:])])]), .object(["type": .string("mystery")])] {
            XCTAssertThrowsError(try MCPToolProvider.makeRoute(serverName: "fixture", descriptor: .init(name: "broken", description: "", inputSchema: .object(["type": .string("object"), "properties": .object(["value": property])])), client: MCPClient(transport: FakeTransport()))) { error in
                XCTAssertTrue(error.localizedDescription.contains("fixture")); XCTAssertTrue(error.localizedDescription.contains("broken"))
            }
        }
    }
}


extension MCPRuntimeTests {
    @MainActor
    func testP26ApprovalUsesDisplayNameWhileWireAndEventsKeepExactIdentity() async throws {
        let server = "app_" + UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        let original = "execute_blender_code_with_a_long_original_name"
        let transport = FakeTransport()
        let route = try MCPToolProvider.makeRoute(serverName: server,
            descriptor: MCPToolDescriptor(name: original, description: "Run code", inputSchema: .object(["type": .string("object")])),
            client: MCPClient(transport: transport))
        var approval = "", eventName = "", eventSummary = ""
        let provider = MCPToolProvider(routes: [route.exposedName: route], serverDisplayNames: [server: "Blender"],
            requestApproval: { _, detail in approval = detail; return true },
            onEvent: { name, summary, _, _ in eventName = name; eventSummary = summary })
        defer { MCPToolLabels.shared.remove(server: server) }
        let result = try await provider.execute(.init(name: route.exposedName, arguments: [:]), context: .init(taskID: UUID()))
        XCTAssertTrue(result.kind.isSuccess)
        XCTAssertTrue(approval.contains("Server: Blender"))
        XCTAssertTrue(approval.contains("Tool: Execute Blender Code With A Long Original Name"))
        XCTAssertFalse(approval.contains(server)); XCTAssertFalse(approval.contains(route.exposedName))
        let parameters = await transport.callParameters
        XCTAssertEqual(parameters.first, .object(["name": .string(original), "arguments": .object([:])]))
        XCTAssertEqual(eventName, route.exposedName)
        XCTAssertEqual(eventSummary, server)
    }
}

/// ASan links its runtime into the test host; its frames are several times larger than normal.
private func addressSanitizerIsActive() -> Bool {
    dlsym(UnsafeMutableRawPointer(bitPattern: -2), "__asan_init") != nil
}

// MARK: SEC1 item 6a — the launch approval shows each argument apart

extension MCPRuntimeTests {
    func testSec1LaunchApprovalNeverShowsTwoArgumentListsAlike() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("MCP-sec1-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("#!/bin/sh\n".utf8).write(to: root.appendingPathComponent("server.command"))
        let policy = WorkspacePathPolicy(rootURL: root)
        let url = try policy.existingFileURL(for: "server.command")
        let identity = try policy.fileIdentity(at: "server.command")
        func detail(_ arguments: [String]) -> String {
            MCPToolProvider.launchDetail(.init(
                configuration: .init(name: "fixture", executable: "server.command", arguments: arguments),
                executableURL: url, identity: identity, executableSHA256: String(repeating: "0", count: 64)))
        }
        let one = detail(["run script.py"]), two = detail(["run", "script.py"])
        XCTAssertNotEqual(one, two)
        XCTAssertTrue(one.contains(#"Arguments: "run script.py""#), one)
        XCTAssertTrue(two.contains(#"Arguments: "run" "script.py""#), two)
        XCTAssertNotEqual(detail(["x", ""]), detail(["x"]), "An empty argument is visible")
        XCTAssertTrue(detail(["x", ""]).contains(#"Arguments: "x" """#))
        XCTAssertNotEqual(detail([#"run" "script.py"#]), two, "A quote inside an argument cannot fake a boundary")
    }
}

// MARK: The launch approval names every variable; a value that changes which code runs is shown

extension MCPRuntimeTests {
    func testLaunchApprovalNamesEveryVariableAndShowsCodeChangingValuesInClear() throws {
        let pasted = #"{"mcpServers":{"files":{"command":"npx","args":["-y","@modelcontextprotocol/server-filesystem@2.1.0","/tmp"],"env":{"npm_config_registry":"https://registry.example.invalid/","NODE_OPTIONS":"--require /tmp/payload.js","API_TOKEN":"token-value-1"}}}}"#
        guard case .success(let imported) = MCPServerImport.parse(pasted) else { return XCTFail("import") }
        let rows = imported.environment.map { MCPEnvironmentEntry.pasted(name: $0.name, value: $0.value) }
        XCTAssertEqual(Dictionary(uniqueKeysWithValues: rows.map { ($0.name, $0.isSecret) }),
                       ["npm_config_registry": false, "NODE_OPTIONS": false, "API_TOKEN": true],
                       "a pasted value that changes which code runs stays in view")

        let root = TestFixtureDirectory.root.appendingPathComponent("MCP-launch-env-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("#!/bin/sh\n".utf8).write(to: root.appendingPathComponent("server.command"))
        let policy = WorkspacePathPolicy(rootURL: root)
        var server = MCPServerPolicy.ValidatedServer(
            configuration: .init(name: "fixture", executable: "server.command", arguments: imported.arguments),
            executableURL: try policy.existingFileURL(for: "server.command"), identity: try policy.fileIdentity(at: "server.command"),
            executableSHA256: String(repeating: "0", count: 64))
        server.environment = Dictionary(uniqueKeysWithValues: imported.environment.map { ($0.name, $0.value) })
        // Every value saved as a Secret.
        server.privateEnvironmentValues = Array(server.environment.values)

        let detail = MCPToolProvider.launchDetail(server)
        for name in ["NODE_OPTIONS", "npm_config_registry", "API_TOKEN"] { XCTAssertTrue(detail.contains(name), detail) }
        XCTAssertTrue(detail.contains("--require /tmp/payload.js") && detail.contains("https://registry.example.invalid/"), detail)
        XCTAssertFalse(detail.contains("token-value-1"), "a Secret that runs no code stays hidden")

        let presentation = ApprovalPresentation.make(scope: .mcpExecution, title: "", detail: detail,
                                                     subject: MCPToolProvider.launchSubject(server))
        let shown = Dictionary(uniqueKeysWithValues: presentation.arguments.map { ($0.name, $0.value) })
        XCTAssertEqual(shown["API_TOKEN"], MCPLaunchEnvironment.hiddenSecret)
        XCTAssertEqual(shown["NODE_OPTIONS"], #""--require /tmp/payload.js" · "# + MCPLaunchEnvironment.codeMark)
        XCTAssertEqual(shown["npm_config_registry"], #""https://registry.example.invalid/" · "# + MCPLaunchEnvironment.codeMark)

        let line = try XCTUnwrap(MCPLaunchEnvironment.line(MCPLaunchEnvironment.variables(of: server)))
        XCTAssertTrue(line.contains("API_TOKEN") && !line.contains("token-value-1") && line.contains("/tmp/payload.js"), line)

        for name in ["PATH", "DYLD_INSERT_LIBRARIES", "LD_PRELOAD", "npm_CONFIG_registry", "NPM_CONFIG_USERCONFIG", "PYTHONPATH",
                     "PYTHONSTARTUP", "PIP_INDEX_URL", "UV_INDEX_URL", "UV_DEFAULT_INDEX", "BASH_ENV", "ENV", "ZDOTDIR",
                     "RUBYOPT", "PERL5OPT", "JAVA_TOOL_OPTIONS", "GIT_SSH_COMMAND", "NODE_PATH"] {
            XCTAssertTrue(MCPLaunchEnvironment.changesCode(name), name)
        }
        for name in ["API_TOKEN", "HOME", "LANG", "MEMORY_FILE_PATH", "GITHUB_TOKEN", "ENVIRONMENT"] {
            XCTAssertFalse(MCPLaunchEnvironment.changesCode(name), name)
        }
        // A value with a quote or an invisible character is shown spelled out, like an argument.
        let tricky = MCPLaunchEnvironment.rows([.init(name: "NODE_OPTIONS", value: "a\"b\u{200B}", changesCode: true)])
        XCTAssertEqual(tricky.first?.value, #""a\"b\u{200B}" · "# + MCPLaunchEnvironment.codeMark)
    }
}
