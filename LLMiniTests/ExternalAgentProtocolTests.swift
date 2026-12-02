import Foundation
import CryptoKit
import XCTest
import MLXLMCommon
@testable import LLMini

final class ExternalAgentProtocolTests: XCTestCase {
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

    func testAuditA203ShutdownJoinsDetachedInheritedPipeWriters() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("ExternalTree-\(UUID().uuidString)")
        let bin = root.appendingPathComponent("bin")
        try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
        let executable = bin.appendingPathComponent("python3"), receipt = root.appendingPathComponent("child.pid")
        try Data("""
            #!/usr/bin/python3
            import os,time,subprocess,sys
            child=subprocess.Popen(['/bin/sleep','60'], start_new_session=True)
            with open(\(String(reflecting: receipt.path)),'w') as f: f.write(str(child.pid))
            for line in sys.stdin:
                if 'shutdown' in line: break
            """.utf8).write(to: executable)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: executable.path)
        let session = try ExternalMLXEngine.Session.start(in: .init(root: root))
        for _ in 0..<200 where !FileManager.default.fileExists(atPath: receipt.path) { try await Task.sleep(for: .milliseconds(10)) }
        let pid = try XCTUnwrap(Int32(try String(contentsOf: receipt, encoding: .utf8)))
        let identity = try XCTUnwrap(TerminalBackgroundProcesses.Identity.capture(pid))
        ProcessLifecycleEvidence.snapshot(name: #function, phase: "active")
        let done = AuditShutdownFlag()
        let shutdown = Task { await session.shutdown(gracePeriod: 0.1); done.mark() }
        for _ in 0..<400 where !done.finished { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertTrue(done.finished, "Shutdown must join without waiting for inherited pipe EOF")
        XCTAssertFalse(identity.matches(), "Detached writer must be terminated")
        // Always clean up the deliberately failing baseline fixture.
        if identity.matches() { Darwin.kill(pid, SIGKILL) }
        await shutdown.value
        try? FileManager.default.removeItem(at: root)
    }

    func testAuditA203StalledStdinCannotBlockJoinedShutdown() async throws {
        let (root, session) = try worker("stall")
        let done = AuditShutdownFlag(), pid = session.processIdentifier
        let request = Task { try? await session.count(messages: [["role": "user", "content": String(repeating: "x", count: 4 * 1024 * 1024)]], template: [:]) }
        try await Task.sleep(for: .milliseconds(300))
        ProcessLifecycleEvidence.snapshot(name: #function, phase: "active")
        let watchdog = Task.detached {
            for _ in 0..<300 where !done.finished { try? await Task.sleep(for: .milliseconds(10)) }
            let forced = !done.finished
            if forced { Darwin.kill(pid, SIGKILL) }
            return forced
        }
        await session.stop()
        done.mark()
        request.cancel(); _ = await request.value
        let forced = await watchdog.value
        XCTAssertFalse(forced, "Stop must run while a full stdin pipe is waiting for its reader")
        let identity = TerminalBackgroundProcesses.Identity.capture(pid)
        XCTAssertNil(identity)
        try? FileManager.default.removeItem(at: root)
    }

    func testAuditA203CancelledPartialFrameJoinsWorkerBeforeReturning() async throws {
        let (root, session) = try worker("stall")
        let pid = session.processIdentifier
        let request = Task { try? await session.count(messages: [["role": "user", "content": String(repeating: "x", count: 4 * 1024 * 1024)]], template: [:]) }
        try await Task.sleep(for: .milliseconds(300))
        request.cancel(); _ = await request.value
        XCTAssertNil(TerminalBackgroundProcesses.Identity.capture(pid), "Cancelled partial JSONL cannot leave a writer or worker behind")
        await session.shutdown()
        try? FileManager.default.removeItem(at: root)
    }

    func testAuditA205FailedLaunchesReleasePipeDescriptors() async throws {
        func descriptors() -> Int {
            Int(proc_pidinfo(getpid(), PROC_PIDLISTFDS, 0, nil, 0))
        }
        let missing = TestFixtureDirectory.root.appendingPathComponent("missing-interpreter-\(UUID().uuidString)")
        _ = await ExternalMLXEngine.runProcess(missing, [], timeout: 0.1)
        let before = descriptors()
        for _ in 0..<12 {
            if case .success = await ExternalMLXEngine.runProcess(missing, [], timeout: 0.1) {
                XCTFail("Missing interpreter launched")
            }
        }
        XCTAssertLessThanOrEqual(descriptors(), before + 4 * MemoryLayout<proc_fdinfo>.stride,
            "Failed launches must join readers and close every pipe endpoint")
    }

    func testMetadataReadsRejectSparseOversizeAndSymlinksBeforeUnboundedAllocation() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("BoundedMetadata-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let large = root.appendingPathComponent("large.json")
        XCTAssertTrue(FileManager.default.createFile(atPath: large.path, contents: Data("{}".utf8)))
        let handle = try FileHandle(forWritingTo: large)
        try handle.truncate(atOffset: 8 * 1_024 * 1_024 * 1_024)
        try handle.close()
        let snapshot = try BoundedFileReader.read(at: large, maximumBytes: 512)
        XCTAssertEqual(snapshot.data.count, 512)
        XCTAssertTrue(snapshot.isTruncated)
        XCTAssertThrowsError(try BoundedFileReader.completeData(at: large, maximumBytes: 512))
        let target = root.appendingPathComponent("small.json")
        try Data("{}".utf8).write(to: target)
        XCTAssertEqual(try BoundedFileReader.completeData(at: target, maximumBytes: 2), Data("{}".utf8))
        let link = root.appendingPathComponent("link.json")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: target)
        XCTAssertThrowsError(try BoundedFileReader.completeData(at: link, maximumBytes: 512))
    }

    func testTemplateAdmissionRejectsSymlinksOversizeAndChangedDigestInsteadOfFallback() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("TemplateAdmission-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let template = root.appendingPathComponent("chat_template.jinja")
        let fallback = root.appendingPathComponent("tokenizer_config.json")
        try Data(#"{"chat_template":"tools fallback"}"#.utf8).write(to: fallback)
        try Data("tools original".utf8).write(to: template)
        let digest = try XCTUnwrap(ExternalAgentProtocol.templateDigest(at: root))
        XCTAssertNotNil(ExternalAgentProtocol.inferredCapability(directory: root, digest: digest))
        // A replacement between digest admission and capability inspection
        // must not classify different executable template bytes.
        try Data("tools replacement".utf8).write(to: template, options: .atomic)
        XCTAssertNil(ExternalAgentProtocol.inferredCapability(directory: root, digest: digest))
        try FileManager.default.removeItem(at: template)
        try FileManager.default.createSymbolicLink(at: template, withDestinationURL: fallback)
        XCTAssertNil(ExternalAgentProtocol.templateDigest(at: root))
        XCTAssertNil(ExternalAgentProtocol.inferredCapability(directory: root, digest: digest))
        try FileManager.default.removeItem(at: template)
        XCTAssertTrue(FileManager.default.createFile(atPath: template.path, contents: Data()))
        let handle = try FileHandle(forWritingTo: template)
        try handle.truncate(atOffset: 8 * 1_024 * 1_024 * 1_024)
        try handle.close()
        XCTAssertNil(ExternalAgentProtocol.templateDigest(at: root))
        XCTAssertNil(ExternalAgentProtocol.inferredCapability(directory: root, digest: digest))
        try FileManager.default.removeItem(at: template)
        let configHandle = try FileHandle(forWritingTo: fallback)
        try configHandle.truncate(atOffset: 8 * 1_024 * 1_024 * 1_024)
        try configHandle.close()
        XCTAssertNil(ExternalAgentProtocol.templateDigest(at: root))
        XCTAssertNil(ExternalAgentProtocol.inferredCapability(directory: root, digest: digest))
    }

    func testReasoningUsesExternalAdmittedTemplateInsteadOfNativeSidecar() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("ReasoningTemplate-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let supported = "{% for m in messages %}{% if m.reasoning_content %}{{ m.reasoning_content }}{% endif %}{% endfor %}"
        try JSONSerialization.data(withJSONObject: ["chat_template": supported])
            .write(to: root.appendingPathComponent("tokenizer_config.json"))
        try JSONSerialization.data(withJSONObject: ["chat_template": "unused"])
            .write(to: root.appendingPathComponent("chat_template.json"))
        XCTAssertEqual(ToolTurnReasoningCarrier.fields(in: ExternalAgentProtocol.templateSource(at: root)), ["reasoning_content"])
        try Data("selected unsupported".utf8).write(to: root.appendingPathComponent("chat_template.jinja"))
        XCTAssertEqual(ToolTurnReasoningCarrier.fields(in: ExternalAgentProtocol.templateSource(at: root)), [])
    }

    private var tools: [ToolSpec] {
        let parameters: [String: any Sendable] = [
            "type": "object", "properties": ["path": ["type": "string"], "content": ["type": "string"],
                "overwrite": ["type": "boolean"]], "required": ["path", "content"]
        ]
        let function: [String: any Sendable] = ["name": "write_file", "parameters": parameters]
        return [["type": "function", "function": function]]
    }
    private var function: ToolCall.Function {
        .init(name: "write_file", arguments: ["path": .string("result.txt"), "content": .string("orchid\n")])
    }
    private var json: String {
        #"<ifm|tool_calls><ifm|tool_call>{"name":"write_file","arguments":{"path":"result.txt","content":"orchid\n"}}</ifm|tool_call></ifm|tool_calls>"#
    }
    private var xml: String {
        "<tool_call>\n<function=write_file>\n<parameter=path>\nresult.txt\n</parameter>\n<parameter=content>\norchid\n\n</parameter>\n</function>\n</tool_call>"
    }
    private func parse(_ raw: String, _ dialect: ExternalAgentProtocol.Dialect = .ifmJSON,
                       stopped: Bool = false, finish: String? = "stop") throws -> ExternalAgentProtocol.Parsed {
        try ExternalAgentProtocol.parse(raw, dialect: dialect, tools: tools, generationID: "session_3",
            stopped: stopped, finishReason: finish)
    }

    func testStructuredTranscriptPreservesCallsIDsResultsAndReasoning() throws {
        let call = ToolCall(function: function, id: "first")
        let prompt = try ExternalAgentProtocol.Prompt(messages: [.system("project rules"), .user("write"),
            .assistant("<think>reason</think>", toolCalls: [call]), .tool("ERROR: permission denied", id: "first"),
            .assistant("No file changed."), .user("read another")], tools: tools,
            template: ["enable_thinking": "false"], dialect: .ifmJSON)
        XCTAssertEqual(prompt.messages[2].tool_calls?.first?.function, function)
        XCTAssertEqual(prompt.messages[2].tool_calls?.first?.id, "first")
        XCTAssertEqual(prompt.messages[2].reasoning_content, "reason", "Only the package template controls rendering of retained history")
        XCTAssertEqual(prompt.messages[2].content, "")
        XCTAssertEqual(prompt.messages[3].tool_call_id, "first")
        XCTAssertEqual(prompt.messages[3].content, "ERROR: permission denied")
        XCTAssertEqual(prompt.template["tool_call_format"], .string("json"))
        XCTAssertEqual(prompt.template["enable_thinking"], .bool(false))
        let object = try prompt.object()
        XCTAssertEqual(object["version"] as? Int, 2)
        XCTAssertEqual((object["tools"] as? [Any])?.count, 1)
    }

    func testIncompleteForeignAndDuplicateToolResultsAreRefused() {
        let call = ToolCall(function: function, id: "one")
        for messages: [Chat.Message] in [
            [.user("write"), .assistant("", toolCalls: [call])],
            [.user("write"), .tool("done", id: "foreign")],
            [.user("write"), .assistant("", toolCalls: [call]), .tool("done", id: "one"), .tool("done", id: "one")],
            [.user("write"), .assistant("", toolCalls: [call, call]), .tool("done", id: "one")]
        ] {
            XCTAssertThrowsError(try ExternalAgentProtocol.Prompt(messages: messages, tools: tools,
                template: [:], dialect: .ifmJSON))
        }
    }

    func testIFMCompleteJSONProducesOneStableIDAndExactBytes() throws {
        let result = try parse(json)
        XCTAssertEqual(result.calls.map(\.function), [function])
        XCTAssertEqual(result.calls.first?.id, "external_session_3_0")
        XCTAssertEqual(result.visible, "")
        XCTAssertEqual(try parse(json).calls, result.calls)
    }

    func testQwenXMLPreservesStringNewlinesAndTypesScalars() throws {
        XCTAssertEqual(try parse(xml, .qwenXML).calls.map(\.function), [function])
        let boolean = xml.replacingOccurrences(of: "</function>", with: "<parameter=overwrite>\ntrue\n</parameter>\n</function>")
        XCTAssertEqual(try parse(boolean, .qwenXML).calls.first?.function.arguments["overwrite"], .bool(true))
        XCTAssertThrowsError(try parse(boolean.replacingOccurrences(of: "true", with: "tru"), .qwenXML))
    }

    func testEveryTruncatedEnvelopeIsNonExecutable() throws {
        for (text, dialect) in [(json, ExternalAgentProtocol.Dialect.ifmJSON), (xml, .qwenXML)] {
            for end in text.indices.dropFirst() {
                if let parsed = try? parse(String(text[..<end]), dialect) {
                    XCTAssertTrue(parsed.calls.isEmpty, "Executed partial response at \(end)")
                }
            }
        }
    }

    func testCancelledLengthAndMissingTerminalNeverDispatchCalls() {
        XCTAssertThrowsError(try parse(json, stopped: true))
        XCTAssertThrowsError(try parse(json, finish: "length"))
        XCTAssertThrowsError(try parse(json, finish: nil))
    }

    func testMalformedArgumentsTrailingTextDuplicateAndUnknownCallsAreRefused() {
        for text in [json.replacingOccurrences(of: #""path":"result.txt""#, with: #""path":broken"#),
                     json + " File created.", json.replacingOccurrences(of: "write_file", with: "run_anything"),
                     json.replacingOccurrences(of: "</ifm|tool_calls>", with: String(json.dropFirst("<ifm|tool_calls>".count)))] {
            XCTAssertThrowsError(try parse(text), text)
        }
        XCTAssertThrowsError(try parse(xml.replacingOccurrences(of: "</function>",
            with: "<parameter=path>\nanother\n</parameter></function>"), .qwenXML))
        XCTAssertThrowsError(try parse(json.replacingOccurrences(of: #""path":"result.txt""#,
            with: #""path":"wrong","p\u0061th":"result.txt""#)))
    }

    func testReasoningAndQuotedExamplesCannotExecute() throws {
        for text in ["```xml\n" + json + "\n```", "> " + json, "Example:\n" + json,
                     "<think>" + json + "</think>Finished.", "<think>" + json] {
            XCTAssertTrue(try parse(text).calls.isEmpty)
        }
        XCTAssertEqual(try parse("<think>Use a file tool.</ifm|think>" + json).calls.count, 1)
    }

    func testControlDelimitersSurviveAllStreamingChunkBoundaries() throws {
        let text = "<think>brief</ifm|think>" + json
        for split in text.indices {
            var raw = String(text[..<split])
            let prefix = ExternalAgentProtocol.visiblePrefix(raw)
            XCTAssertFalse(prefix.contains("<ifm|tool"))
            raw += text[split...]
            XCTAssertEqual(try parse(raw).calls.map(\.function), [function])
        }
    }

    func testGeneratedCallsBeyondSixteenSurviveAllCodecsAndOutgoingHistory() throws {
        let expectedCount = 17
        let body = (0..<expectedCount).map { index in
            "<ifm|tool_call>{\"name\":\"write_file\",\"arguments\":{\"path\":\"\(index)\",\"content\":\"x\"}}</ifm|tool_call>"
        }.joined()
        let raw = "<ifm|tool_calls>" + body + "</ifm|tool_calls>"
        let parsed = try parse(raw)
        XCTAssertEqual(parsed.calls.count, expectedCount)
        let manyXML = (0..<expectedCount).map { xml.replacingOccurrences(of: "result.txt", with: "\($0).txt") }.joined()
        XCTAssertEqual(try parse(manyXML, .qwenXML).calls.count, expectedCount)
        let validated = try ExternalAgentProtocol.validate(response(parsed.calls.map(\.function), raw: raw),
            raw: raw, tools: tools, generationID: "many", stopped: false, finishReason: "stop")
        XCTAssertEqual(validated.calls.count, expectedCount)
        let defaultRaw = DefaultToolProtocol.opening
            + String(decoding: try JSONEncoder().encode(parsed.calls.map(\.function)), as: UTF8.self)
            + DefaultToolProtocol.closing
        XCTAssertEqual(try DefaultToolProtocol.parse(defaultRaw, tools: tools, generationID: "many", finishReason: "stop").calls.count, expectedCount)
        let messages: [Chat.Message] = [.user("write"), .assistant("", toolCalls: parsed.calls)]
            + parsed.calls.map { .tool("done", id: $0.id!) }
        let prompt = try ExternalAgentProtocol.Prompt(messages: messages, tools: tools, template: [:], dialect: .ifmJSON)
        XCTAssertEqual(prompt.messages[1].tool_calls?.map(\.function), parsed.calls.map(\.function))
        XCTAssertNoThrow(try prompt.object())
    }

    func testGeneratedLargeArgumentAndLongHistoryStayWithinRealTransportBounds() throws {
        let content = String(repeating: "x", count: 256 * 1024 + 1)
        let parsed = try parse(json.replacingOccurrences(of: "orchid", with: content))
        XCTAssertEqual(parsed.calls.first?.function.arguments["content"], .string(content + "\n"))
        XCTAssertEqual(try parse(xml.replacingOccurrences(of: "orchid", with: content), .qwenXML)
            .calls.first?.function.arguments["content"], .string(content + "\n"))
        let validated = try ExternalAgentProtocol.validate(response(parsed.calls.map(\.function)), raw: "raw",
            tools: tools, generationID: "large", stopped: false, finishReason: "stop")
        XCTAssertEqual(validated.calls.map(\.function), parsed.calls.map(\.function))
        var messages = (0..<4_097).map { index in
            index.isMultiple(of: 2) ? Chat.Message.user("Continue \(index)") : .assistant("Observed \(index)")
        }
        messages.append(.assistant("", toolCalls: parsed.calls))
        messages.append(.tool("done", id: parsed.calls[0].id!))
        let prompt = try ExternalAgentProtocol.Prompt(messages: messages, tools: tools, template: [:], dialect: .ifmJSON)
        XCTAssertEqual(prompt.messages.count, 4_099)
        XCTAssertEqual(prompt.messages[4_097].tool_calls?.first?.function, parsed.calls.first?.function)
        XCTAssertNoThrow(try prompt.object())
        let oversized = try ExternalAgentProtocol.Prompt(messages: [.user(String(repeating: "x", count: 8 * 1024 * 1024))],
            tools: tools, template: [:], dialect: .ifmJSON)
        XCTAssertThrowsError(try oversized.object(), "The independent serialized transport bound remains")
    }

    func testPythonCodecAcceptsManyCallsAndLargeArguments() async throws {
        let script = "import json, hashlib, types, re\n" + ExternalAgentProtocol.codecProgram + "\n" + """
        functions = [{'name': 'write_file', 'arguments': {'path': str(i), 'content': 'x' * (1024 * 1024 + 1) if i == 0 else 'x'}} for i in range(17)]
        assert len(codec_calls(functions)) == 17
        assert len(codec_blocks('<a>x</a>' * 17, '<a>', '</a>')) == 17
        raw = _DEFAULT_START + json.dumps(functions) + _DEFAULT_END
        state = {'tokenizer': types.SimpleNamespace(chat_template='')}
        wire = {'version': 3, 'dialect': 'default-json-v1', 'tools': []}
        result = codec_response(raw, wire, state, 'stop')
        assert result['functions'] == functions
        print('valid')
        """
        let result = await ExternalMLXEngine.runProcess(URL(fileURLWithPath: "/usr/bin/python3"), ["-c", script])
        guard case .success(let data) = result else { return XCTFail("Codec subprocess: \(result)") }
        XCTAssertEqual(String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines), "valid")
    }

    func testDefaultProtocolStreamAcceptsAggregateBeyondTwoMiB() async throws {
        let thought = String(repeating: "x", count: 2 * 1024 * 1024 + 1)
        let call = try DefaultToolProtocol.requestText(ToolCall(function: function))
        let source = AsyncThrowingStream<Generation, Error> { continuation in
            for chunk in ["<think>", thought, "</think>", call] { continuation.yield(.chunk(chunk)) }
            continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 10, generationTokenCount: 3,
                promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
            continuation.finish()
        }
        var visible = ""
        var calls: [ToolCall.Function] = []
        for try await event in DefaultToolProtocol.validating(source, tools: tools) {
            if case .chunk(let text) = event { visible += text }
            if case .toolCall(let call) = event { calls.append(call.function) }
        }
        XCTAssertEqual(calls, [function])
        XCTAssertTrue(visible.contains(thought))
    }

    func testOldChatPromptHasNoToolsAndNoNewConsent() throws {
        let prompt = try ExternalAgentProtocol.Prompt(messages: [.user("hello"), .assistant("world")],
            tools: [], template: [:], dialect: nil)
        XCTAssertNil(prompt.dialect)
        XCTAssertTrue(prompt.tools.isEmpty)
        XCTAssertEqual(prompt.messages[1].content, "world")
        XCTAssertThrowsError(try ExternalAgentProtocol.Prompt(messages: [.user("hi")],
            tools: tools, template: [:], dialect: nil))
    }

    func testAPI3PromptUsesVersionThreeWithoutChangingLegacyWireFields() throws {
        for dialect in [ExternalAgentProtocol.Dialect.ifmJSON, .qwenXML, .tokenizer, .defaultJSON] {
            let prompt = try ExternalAgentProtocol.Prompt(messages: [.system("rules"), .user("write")], tools: tools,
                template: ["enable_thinking": "false"], dialect: dialect)
            let object = try prompt.object()
            XCTAssertEqual(Set(object.keys), ["version", "dialect", "messages", "tools", "template"])
            XCTAssertEqual(prompt.version, dialect == .tokenizer || dialect == .defaultJSON ? 3 : 2)
            let expectedMessages: [[String: String]] = [["role": "system", "content": "rules"], ["role": "user", "content": "write"]]
            XCTAssertEqual(try JSONSerialization.data(withJSONObject: object["messages"]!, options: [.sortedKeys]),
                           try JSONSerialization.data(withJSONObject: expectedMessages, options: [.sortedKeys]))
        }
    }

    func testTemplateRegistryDoesNotDependOnModelNameOrPinnedRuntimeVersions() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("CodecRegistry-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let description = ExternalMLXEngine.Description(executable: "/fixture/python", python: "3.12", mlx: "future",
            mlxLM: "future", architectures: ["future"], environmentFingerprint: String(repeating: "a", count: 64))
        for (template, dialect) in [("tools <ifm|tool_calls> tool_call_format", ExternalAgentProtocol.Dialect.ifmJSON),
                                    ("tools <ifm|tool_calls> tool_call_format <ifm|arg_key>", .tokenizer),
                                    ("tools <tool_call><function=", .qwenXML), ("tools native future syntax", .tokenizer),
                                    ("ordinary chat template", .defaultJSON)] {
            try Data(template.utf8).write(to: root.appendingPathComponent("chat_template.jinja"))
            let capability = try XCTUnwrap(ExternalAgentProtocol.capability(config: ["model_type": "new_architecture"],
                directory: root, layout: .init(root: root), description: description))
            XCTAssertEqual(capability.dialect, dialect)
            XCTAssertEqual(capability.templateSHA256, ExternalAgentProtocol.templateDigest(at: root))
        }
    }

    private func response(_ functions: [ToolCall.Function], raw: String = "raw", digest: String? = nil) -> ExternalAgentProtocol.CodecResponse {
        .init(version: 3, codec: "json_tools", rawSHA256: digest ?? SHA256.hash(data: Data(raw.utf8)).map { String(format: "%02x", $0) }.joined(),
              functions: functions, visible: functions.isEmpty ? raw : "")
    }

    func testAPI3ResponsesKeepSwiftIDsAndRejectChangedBytesMissingTerminalUnknownAndDuplicateCalls() throws {
        let valid = response([function])
        let parsed = try ExternalAgentProtocol.validate(valid, raw: "raw", tools: tools, generationID: "native_4", stopped: false, finishReason: "stop")
        XCTAssertEqual(parsed.calls.first?.id, "external_native_4_0")
        XCTAssertEqual(parsed.calls.first?.function, function)
        XCTAssertThrowsError(try ExternalAgentProtocol.validate(response([function], digest: String(repeating: "0", count: 64)),
            raw: "raw", tools: tools, generationID: "test", stopped: false, finishReason: "stop"))
        // an unknown name reaches the tool router, which answers the
        // model "Unknown tool" instead of the transport ending the task.
        XCTAssertEqual(try ExternalAgentProtocol.validate(response([.init(name: "unknown", arguments: function.arguments)]),
            raw: "raw", tools: tools, generationID: "test", stopped: false, finishReason: "stop").calls.count, 1)
        for finish: String? in ["length", nil] {
            XCTAssertThrowsError(try ExternalAgentProtocol.validate(valid, raw: "raw", tools: tools, generationID: "test", stopped: false, finishReason: finish))
        }
        XCTAssertThrowsError(try ExternalAgentProtocol.validate(valid, raw: "raw", tools: tools, generationID: "test", stopped: true, finishReason: "stop"))
    }

    func testShippedPythonWorkerCompilesWithoutLoadingModels() async throws {
        let encoded = Data(ExternalMLXEngine.workerProgram.utf8).base64EncodedString()
        let script = "import ast, base64; ast.parse(base64.b64decode('\(encoded)')); print('valid')"
        let result = await ExternalMLXEngine.runProcess(URL(fileURLWithPath: "/usr/bin/python3"), ["-c", script])
        guard case .success(let data) = result else { return XCTFail("Worker syntax failed: \(result)") }
        XCTAssertEqual(String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines), "valid")
    }

    func testNativeIFMFinalAnswerRemainsVisibleToAppThinkingParser() async throws {
        let raw = "<think>The write was denied. Stop.</ifm|think>Permission denied; no changes were made."
        let input = try JSONSerialization.data(withJSONObject: ["raw": raw]).base64EncodedString()
        let script = "import json, hashlib, base64, types\n" + ExternalAgentProtocol.codecProgram + "\n" + """
        raw = json.loads(base64.b64decode('\(input)'))['raw']
        template = '<ifm|tool_calls> tool_call_format <ifm|arg_key> render_tool_calls_block message.content message.tool_calls'
        state = {'tokenizer': types.SimpleNamespace(chat_template=template)}
        wire = {'version': 3, 'dialect': 'tokenizer-codec-v1', 'tools': []}
        print(json.dumps(codec_response(raw, wire, state, 'stop')))
        """
        let result = await ExternalMLXEngine.runProcess(URL(fileURLWithPath: "/usr/bin/python3"), ["-c", script])
        guard case .success(let data) = result else { return XCTFail("Codec subprocess: \(result)") }
        let response = try JSONDecoder().decode(ExternalAgentProtocol.CodecResponse.self, from: data)
        let parsed = try ExternalAgentProtocol.validate(response, raw: raw, tools: [], generationID: "final-ifm",
            stopped: false, finishReason: "stop")
        XCTAssertTrue(parsed.calls.isEmpty)
        let displayed = ThinkingParser.parse(parsed.visible)
        XCTAssertEqual(displayed.answer.trimmingCharacters(in: .whitespacesAndNewlines),
                       "Permission denied; no changes were made.")
        XCTAssertEqual(displayed.thinking, "The write was denied. Stop.")
    }

    func testAPI3EnforcesFrozenCatalogBoundsBeforePublishingBatch() throws {
        let items: [String: any Sendable] = ["type": "string", "minLength": 1, "maxLength": 32]
        let groups: [String: any Sendable] = ["type": "array", "minItems": 1, "maxItems": 3,
                                            "uniqueItems": true, "items": items]
        let count: [String: any Sendable] = ["type": "integer", "minimum": 1, "maximum": 10]
        let properties: [String: any Sendable] = ["groups": groups, "count": count]
        let parameters: [String: any Sendable] = ["type": "object", "additionalProperties": false,
            "required": ["groups", "count"], "properties": properties]
        let function: [String: any Sendable] = ["name": "select", "parameters": parameters]
        let bounded: [ToolSpec] = [["type": "function", "function": function]]
        let valid = ToolCall.Function(name: "select", arguments: ["groups": .array([.string("files")]), "count": .int(2)])
        XCTAssertEqual(try ExternalAgentProtocol.validate(response([valid]), raw: "raw", tools: bounded,
            generationID: "bounded", stopped: false, finishReason: "stop").calls.count, 1)
        // argument schemas are checked by the tool router, which
        // answers the model with an error; the batch is not refused here.
        let bad = ToolCall.Function(name: "select", arguments: ["groups": .array([]), "count": .int(11)])
        XCTAssertEqual(try ExternalAgentProtocol.validate(response([valid, bad]), raw: "raw", tools: bounded,
            generationID: "bounded", stopped: false, finishReason: "stop").calls.count, 2)
    }

    func testDefaultProtocolRequiresWholeNormalResponseAndPreservesExactBytes() throws {
        let raw = #"<llmmini_tool_calls>[{"name":"write_file","arguments":{"path":"result.txt","content":"orchid\n"}}]</llmmini_tool_calls>"#
        XCTAssertEqual(try DefaultToolProtocol.parse(raw, tools: tools, generationID: "default", finishReason: "stop").calls.map(\.function), [function])
        for end in raw.indices.dropFirst() {
            // A prefix is either no call yet or, once the JSON is whole, the call.
            if let parsed = try? DefaultToolProtocol.parse(String(raw[..<end]), tools: tools, generationID: "x", finishReason: "stop") {
                XCTAssertTrue(parsed.calls.isEmpty || parsed.calls.map(\.function) == [function])
            }
        }
        XCTAssertThrowsError(try DefaultToolProtocol.parse(raw.replacingOccurrences(of: "result.txt", with: "broken\""),
            tools: tools, generationID: "x", finishReason: "stop"))
        // Text after the closing delimiter does not hide the call.
        XCTAssertEqual(try DefaultToolProtocol.parse(raw + "junk", tools: tools, generationID: "x",
            finishReason: "stop").calls.map(\.function), [function])
        XCTAssertThrowsError(try DefaultToolProtocol.parse(raw, tools: tools, generationID: "x", finishReason: "length"))
        XCTAssertEqual(try DefaultToolProtocol.parse("<|channel>thoughtreason<channel|><|channel>final" + raw,
            tools: tools, generationID: "x", finishReason: "stop").calls.map(\.function), [function])
        // a sentence before the call does not hide it; a call quoted
        // in code is still not executed.
        XCTAssertEqual(try DefaultToolProtocol.parse("Let me write the file." + raw, tools: tools, generationID: "x",
            finishReason: "stop").calls.map(\.function), [function])
        XCTAssertTrue(try DefaultToolProtocol.parse("Example: `" + raw + "`", tools: tools, generationID: "x", finishReason: "stop").calls.isEmpty)
        XCTAssertTrue(try DefaultToolProtocol.parse("Example:\n```\n" + raw + "\n```", tools: tools, generationID: "x", finishReason: "stop").calls.isEmpty)
    }

    /// Xortron ended its task on a call the strict decoder
    /// could not read. The usual deviations are now read as calls.
    func testDefaultProtocolReadsCommonCallDeviations() throws {
        let expected = [ToolCall.Function(name: "list_files", arguments: ["path": .string("Sources")])]
        for body in [#"{"name":"list_files","arguments":{"path":"Sources"}}"#,
                     #"[{"name":"list_files","parameters":{"path":"Sources"}}]"#,
                     #"[{"name":"list_files","arguments":"{\"path\":\"Sources\"}"}]"#,
                     #"[{"type":"function","function":{"name":"list_files","arguments":{"path":"Sources"}}}]"#,
                     // Qwen3.8 in acceptance: name inside arguments.
                     #"[{"arguments":{"name":"list_files","path":"Sources"}}]"#,
                     #"[{"name":"list_files","path":"Sources"}]"#] {
            let raw = DefaultToolProtocol.opening + body + DefaultToolProtocol.closing
            XCTAssertEqual(try DefaultToolProtocol.parse(raw, tools: tools, generationID: "x", finishReason: "stop")
                .calls.map(\.function), expected, body)
        }
        // Agents-A1's exact PocketTasks reply: one brace too many.
        let a1 = DefaultToolProtocol.opening + #"[{"name":"replace_file_lines","arguments":{"end_line":14,"new_text":"class TaskManager: ObservableObject {","path":"Sources/PocketTasks/TaskManager.swift","start_line":14,"expected_first_line":"class TaskManager {"}}}]"# + DefaultToolProtocol.closing
        XCTAssertEqual(try DefaultToolProtocol.parse(a1, tools: tools, generationID: "x", finishReason: "stop")
            .calls.first?.function.arguments["new_text"], .string("class TaskManager: ObservableObject {"))
        // Agents-A1's second slip: `}]` missing, envelope closed by the model.
        let short = DefaultToolProtocol.opening + #"[{"name":"list_files","arguments":{"path":"Sources"}"# + DefaultToolProtocol.closing
        XCTAssertEqual(try DefaultToolProtocol.parse(short, tools: tools, generationID: "x", finishReason: "stop")
            .calls.map(\.function), expected)
        // Agents-A1's third slip: Swift interpolation `\(title)` and raw line
        // breaks inside a JSON string. The model meant the backslash.
        let swiftCode = DefaultToolProtocol.opening + #"[{"name":"write_file","arguments":{"path":"T.swift","content":"let a = 1"#
            + "\n" + #"        return \"[✓] \(title)\""}}]"# + DefaultToolProtocol.closing
        XCTAssertEqual(try DefaultToolProtocol.parse(swiftCode, tools: tools, generationID: "x", finishReason: "stop")
            .calls.first?.function.arguments["content"], .string("let a = 1\n" + #"        return "[✓] \(title)""#))
        // Without the closing tag, missing brackets are never invented.
        XCTAssertThrowsError(try DefaultToolProtocol.parse(DefaultToolProtocol.opening + #"[{"name":"list_files","arguments":{"path":"Sources"}"#,
            tools: tools, generationID: "x", finishReason: "stop"))
        let unclosed = DefaultToolProtocol.opening + #"[{"name":"list_files","arguments":{"path":"Sources"}}]"#
        XCTAssertEqual(try DefaultToolProtocol.parse(unclosed, tools: tools, generationID: "x", finishReason: "stop")
            .calls.map(\.function), expected)
    }

    func testGGUFDefaultProtocolUsesChatTemplateAndRetainsDeniedResult() throws {
        let call = ToolCall(function: function, id: "gguf-call-1")
        let envelope = try DefaultToolProtocol.requestText(call)
        let result = try DefaultToolProtocol.resultText(call, content: "ERROR: denied\nNo file changed.")
        let messages = try DefaultToolProtocol.ggufMessages([
            .init(role: "system", content: "Frozen project rules.\n" + DefaultToolProtocol.instructions),
            .init(role: "user", content: "write"), .init(role: "assistant", content: envelope),
            .init(role: "tool", content: result, name: "write_file")])
        XCTAssertEqual(messages.map(\.role), ["system", "user", "assistant", "user"])
        let prompt = try GemmaToolProtocol.formattedPrompt(messages: messages,
            options: .init(reasoningStrength: .none, tools: nil))
        XCTAssertTrue(prompt.contains(envelope))
        XCTAssertTrue(prompt.contains("gguf-call-1"))
        XCTAssertTrue(prompt.contains("ERROR: denied\\nNo file changed."))
        XCTAssertEqual(try DefaultToolProtocol.parse(envelope, tools: tools, generationID: "g", finishReason: "stop").calls.map(\.function), [function])
        XCTAssertThrowsError(try DefaultToolProtocol.parse(envelope, tools: tools, generationID: "g", finishReason: "length"))
    }

    func testDefaultProtocolHistoryKeepsRulesCallResultAndDenial() throws {
        let call = ToolCall(function: function, id: "one")
        let projected = try DefaultToolProtocol.project(messages: [.system("frozen project rules"), .user("write"),
            .assistant("", toolCalls: [call]), .tool("ERROR: denied\n", id: "one")], tools: tools)
        XCTAssertTrue(projected[0].content.hasPrefix("frozen project rules"))
        XCTAssertTrue(projected[0].content.contains("write_file"))
        XCTAssertTrue(projected[2].content.contains("orchid\\n"))
        XCTAssertTrue(projected[3].content.contains("ERROR: denied\\n"))
        XCTAssertEqual(projected[3].role, .user)
        XCTAssertThrowsError(try DefaultToolProtocol.project(messages: [.tool("fake", id: "foreign")], tools: tools))
    }

    func testDefaultStreamShowsReasoningBeforeThePassEndsAndKeepsTheFinalParse() async throws {
        let call = #"<llmmini_tool_calls>[{"name":"write_file","arguments":{"path":"result.txt","content":"orchid\n"}}]</llmmini_tool_calls>"#
        let cases: [[String]] = [
            ["  <thi", "nk>Look at the fi", "les first.</th", "ink>\n", call],
            ["<|channel>thought", "plan", "<channel|>", call],
            ["<think>Just answer.</think>", "\nThe project ", "is PocketTasks."],
            ["No reasoning, ", "only prose."],
            ["<think>plan</think>", "Let me list the files. <llmmi", String(call.dropFirst(6))],
            ["Listing now. ", call],
            ["<think>never closed and cut", " off"],
            [call],
        ]
        for chunks in cases {
            let raw = chunks.joined()
            let (gate, open) = AsyncStream<Void>.makeStream()
            let source = AsyncThrowingStream<Generation, Error> { continuation in
                Task {
                    for chunk in chunks { continuation.yield(.chunk(chunk)) }
                    for await _ in gate { break }
                    continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 10, generationTokenCount: 3,
                        promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
                    continuation.finish()
                }
            }
            var beforeEnd = ""
            var text = ""
            var calls: [ToolCall.Function] = []
            // Only a pass that starts with a call block has nothing to show early.
            var ended = raw.hasPrefix("<llmmini")
            if ended { open.yield() }
            for try await event in DefaultToolProtocol.validating(source, tools: tools) {
                switch event {
                case .chunk(let chunk):
                    text += chunk
                    if !ended { beforeEnd += chunk }
                case .toolCall(let call): calls.append(call.function)
                case .info: break
                }
                if !ended, !beforeEnd.isEmpty {
                    ended = true
                    open.yield()
                }
            }
            let parsed = try DefaultToolProtocol.parse(raw, tools: tools, generationID: "x", finishReason: "stop")
            XCTAssertEqual(calls, parsed.calls.map(\.function), raw)
            if parsed.calls.isEmpty {
                XCTAssertEqual(ThinkingParser.parse(text).answer.trimmingCharacters(in: .whitespacesAndNewlines),
                               ThinkingParser.parse(parsed.visible).answer.trimmingCharacters(in: .whitespacesAndNewlines), raw)
            }
            XCTAssertFalse(text.contains("llmmini_tool_calls"), raw)
            if raw.contains("think>") || raw.contains("thought") {
                XCTAssertTrue(beforeEnd.hasPrefix("<think>"), "Reasoning must be shown while the pass runs: \(raw)")
            }
        }
    }

    func testDefaultStreamRejectsNativePartialCallsAndMissingTerminal() async throws {
        for events: [Generation] in [[.toolCall(.init(function: function))], [.chunk("<llmmini_tool_calls>")]] {
            let source = AsyncThrowingStream<Generation, Error> { continuation in
                for event in events { continuation.yield(event) }
                continuation.finish()
            }
            do {
                for try await event in DefaultToolProtocol.validating(source, tools: tools) {
                    if case .toolCall = event { XCTFail("Unvalidated call escaped") }
                }
                XCTFail("Missing terminal succeeded")
            } catch { }
        }
    }

    func testRawFailureTracePreservesBytesWithoutPublishingToolCalls() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("RawProtocol-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("trace.jsonl")
        XCTAssertTrue(FileManager.default.createFile(atPath: file.path, contents: nil))
        let handle = try FileHandle(forWritingTo: file)
        defer { try? handle.close() }
        let trace = RawProtocolTrace(handle: handle)
        let raw = "<llmmini_tool_calls>\n{\"name\":\"write_file\",\"bad\":\"строка\\n\"}"
        let source = AsyncThrowingStream<Generation, Error> { continuation in
            continuation.yield(.chunk(raw)); continuation.finish()
        }
        var events = 0
        do {
            for try await _ in DefaultToolProtocol.validating(source, tools: tools, trace: trace) { events += 1 }
            XCTFail("Missing terminal succeeded")
        } catch { }
        XCTAssertEqual(events, 0, "Diagnostic bytes must not enter the answer or executor")
        let record = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any])
        XCTAssertEqual(record["raw"] as? String, raw)
        XCTAssertEqual(record["rawBytes"] as? Int, raw.utf8.count)
        XCTAssertEqual(record["truncated"] as? Bool, false)
        XCTAssertNotNil(record["failure"] as? String)
        XCTAssertEqual(record["sha256"] as? String, ContextInspectionRecorder.digest(raw))
        let before = try Data(contentsOf: file)
        XCTAssertFalse(RawProtocolTrace(handle: nil).record(raw, backend: "disabled", finishReason: nil))
        XCTAssertFalse(RawProtocolTrace(handle: handle, maximumBytes: 1).record(raw, backend: "bounded", finishReason: nil))
        XCTAssertEqual(try Data(contentsOf: file), before)
    }

    private func worker(_ behavior: String) throws -> (URL, ExternalMLXEngine.Session) {
        let root = TestFixtureDirectory.root.appendingPathComponent("ExternalAgent-\(UUID().uuidString)")
        let bin = root.appendingPathComponent("bin")
        try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
        let executable = bin.appendingPathComponent("python3")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.withoutEscapingSlashes]
        let encoded = String(decoding: try encoder.encode(json), as: UTF8.self)
        let script = """
        #!/usr/bin/python3
        import json, sys, os, time
        behavior = '\(behavior)'
        output = \(encoded)
        counted = None
        generation = None
        def emit(**reply):
            print(json.dumps(reply), flush=True)
        if behavior == 'stall': time.sleep(900)
        for line in sys.stdin:
            request = json.loads(line)
            op, ident = request['op'], request.get('id')
            if op == 'count':
                counted = request['prompt']
                assert counted['version'] == 2 and counted['tools'][0]['function']['name'] == 'write_file'
                emit(id=ident, ok=True, prompt_tokens=321)
            elif op == 'generate':
                assert request['prompt'] == counted, 'count/generate transcript differs'
                if behavior == 'crash': os._exit(23)
                if behavior == 'invalid_json':
                    print('BROKEN TRANSPORT', flush=True)
                    continue
                generation = ident
                if behavior == 'wait':
                    emit(id=ident, event='token', sequence=0, text='<think>waiting')
                    continue
                if behavior == 'aggregate':
                    text = '<think>' + 'x' * (2 * 1024 * 1024 + 1) + '</think>' + output
                    pieces = [text[i:i + 262144] for i in range(0, len(text), 262144)]
                    for sequence, piece in enumerate(pieces):
                        emit(id=ident, event='token', sequence=sequence, text=piece)
                    emit(id=ident, event='done', ok=True, sequence=len(pieces), finish_reason='stop', tokens=10)
                    continue
                if behavior == 'oversized_frame':
                    emit(id=ident, event='token', sequence=0, text='x' * (4 * 1024 * 1024 + 1))
                    continue
                text = output[:-1] if behavior == 'partial' else output
                emit(id=ident, event='token', sequence=2 if behavior == 'gap' else 0, text=text)
                if behavior in ('duplicate', 'conflict'):
                    emit(id=ident, event='token', sequence=0, text=text if behavior == 'duplicate' else 'conflict')
                emit(id=ident, event='done', ok=True, sequence=1, finish_reason='stop', tokens=10)
            elif op == 'stop' and behavior == 'wait':
                emit(id=generation, event='token', sequence=1, text='</think>' + output)
                emit(id=generation, event='done', ok=True, sequence=2, stopped=True, finish_reason='stop')
            elif op in ('unload', 'shutdown'):
                emit(id=ident, ok=True)
                if op == 'shutdown': break
        """
        try script.write(to: executable, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: executable.path)
        return (root, try ExternalMLXEngine.Session.start(in: .init(root: root)))
    }

    private func workerPrompt() throws -> ExternalAgentProtocol.Prompt {
        try .init(messages: [.system("only project"), .user("write"),
            .assistant("<think>prior step</think>", toolCalls: [.init(function: function, id: "prior")]),
            .tool("ERROR: denied", id: "prior"), .user("try another permitted file")],
            tools: tools, template: [:], dialect: .ifmJSON)
    }

    func testTransportUsesCountedStructuredHistoryAndDeduplicatesEventAcrossReloads() async throws {
        var ids: Set<String> = []
        for _ in 0..<2 {
            let (root, session) = try worker("duplicate")
            let prompt = try workerPrompt()
            let count = try await session.count(prompt: prompt)
            XCTAssertEqual(count, 321)
            var calls: [ToolCall] = []
            for try await event in try await session.chatStream(messages: [], parameters: .init(),
                template: [:], contextLimit: 8192, prompt: prompt) {
                switch event {
                case .toolCall(let call): calls.append(call)
                case .chunk(let text): XCTAssertFalse(text.contains("tool_call"))
                case .info: break
                }
            }
            XCTAssertEqual(calls.map(\.function), [function])
            XCTAssertTrue(ids.insert(try XCTUnwrap(calls.first?.id)).inserted)
            try await session.unload()
            await session.shutdown()
            let alive = await session.isRunning
            XCTAssertFalse(alive)
            try FileManager.default.removeItem(at: root)
        }
    }

    func testBrokenAgentTransportsFailWithoutAnyToolAndJoinWorker() async throws {
        for behavior in ["gap", "conflict", "partial", "invalid_json", "oversized_frame", "crash"] {
            let (root, session) = try worker(behavior)
            let prompt = try workerPrompt()
            _ = try await session.count(prompt: prompt)
            do {
                for try await event in try await session.chatStream(messages: [], parameters: .init(),
                    template: [:], contextLimit: 8192, prompt: prompt) {
                    if case .toolCall = event { XCTFail("Broken stream executed a tool: \(behavior)") }
                }
                XCTFail("Broken stream succeeded: \(behavior)")
            } catch { }
            let alive = await session.isRunning
            XCTAssertFalse(alive, "Failure must join ownership before returning: " + behavior)
            await session.shutdown()
            try FileManager.default.removeItem(at: root)
        }
    }

    func testExternalAgentAccumulatesMoreThanTwoMiBAcrossBoundedFrames() async throws {
        let (root, session) = try worker("aggregate")
        defer { try? FileManager.default.removeItem(at: root) }
        do {
            let prompt = try workerPrompt()
            _ = try await session.count(prompt: prompt)
            var calls: [ToolCall.Function] = []
            var visible = ""
            for try await event in try await session.chatStream(messages: [], parameters: .init(),
                template: [:], contextLimit: 1_048_576, prompt: prompt) {
                if case .toolCall(let call) = event { calls.append(call.function) }
                if case .chunk(let text) = event { visible += text }
            }
            XCTAssertEqual(calls, [function])
            XCTAssertGreaterThan(visible.utf8.count, 2 * 1024 * 1024)
            await session.shutdown()
        } catch {
            await session.shutdown()
            throw error
        }
        let alive = await session.isRunning
        XCTAssertFalse(alive)
    }

    func testStopSuppressesAlreadyBufferedAndLateCalls() async throws {
        let (root, session) = try worker("wait")
        let prompt = try workerPrompt()
        _ = try await session.count(prompt: prompt)
        do {
            for try await event in try await session.chatStream(messages: [], parameters: .init(),
                template: [:], contextLimit: 8192, prompt: prompt) {
                switch event {
                case .chunk: await session.stop()
                case .toolCall: XCTFail("Late tool call after Stop")
                case .info: XCTFail("Stop must cancel the Agent pass")
                }
            }
            XCTFail("Stopped pass succeeded")
        } catch is CancellationError { }
        await session.shutdown()
        let alive = await session.isRunning
        XCTAssertFalse(alive)
        try FileManager.default.removeItem(at: root)
    }
}

extension ExternalAgentProtocolTests {
    func testInterruptedPythonCodecsKeepOnlyStrictCompletePrefixes() async throws {
        let script = "import json, hashlib, types, re, ast, copy\n" + ExternalAgentProtocol.codecProgram + "\n" + #"""
        fn = {'name': 'read_file', 'arguments': {'path': 'a.txt'}}
        state = {'tokenizer': types.SimpleNamespace(chat_template='natural language BEFORE the function call render_tool_calls_block message.content message.tool_calls')}
        fixtures = [
            ('default-json-v1', _DEFAULT_START + json.dumps([fn]) + _DEFAULT_END, _DEFAULT_START + '[{'),
            ('json_tools', '<tool_call>' + json.dumps(fn) + '</tool_call>', '<tool_call>{'),
            ('qwen3_coder', '<tool_call><function=read_file><parameter=path>a.txt</parameter></function></tool_call>', '<tool_call><function='),
            ('ifm-native-v1', '<ifm|tool_calls><ifm|tool_call>' + json.dumps(fn) + '</ifm|tool_call>', '<ifm|tool_call>{'),
            ('mistral', '[TOOL_CALLS]' + json.dumps([fn]), ' trailing incomplete'),
            ('llama-json', '<|python_tag|>' + json.dumps(fn), ' trailing incomplete'),
            ('granite-json', '<|tool_call|>' + json.dumps(fn), ' trailing incomplete'),
            ('gemma4', '<|tool_call>call:read_file{path:<|"|>a.txt<|"|>}<tool_call|>', '<|tool_call>call:write_file{'),
        ]
        for ident, complete, incomplete in fixtures:
            codec_id = lambda _: ident
            wire = {'version': 3, 'dialect': 'default-json-v1' if ident == 'default-json-v1' else 'tokenizer', 'tools': [{'function': {'name':'read_file', 'parameters': {'properties': {'path': {'type':'string'}}}}}]}
            raw = complete + incomplete
            parsed = codec_interrupted_prefix(raw, wire, state)
            assert parsed['functions'] == [fn], (ident, parsed)
            assert parsed['rawSHA256'] == hashlib.sha256(raw.encode()).hexdigest()
            if ident in ('default-json-v1', 'qwen3_coder', 'ifm-native-v1'):
                assert codec_interrupted_prefix('Let me inspect.\n' + raw, wire, state)['functions'] == [fn]
            assert not codec_interrupted_prefix('```\n' + raw, wire, state)['functions'], ident
            assert not codec_interrupted_prefix('<think>' + raw, wire, state)['functions'], ident
        ident = 'default-json-v1'; codec_id = lambda _: ident
        wire = {'version': 3, 'dialect': ident, 'tools': [{'function': {'name':'read_file', 'parameters': {'properties': {'path': {'type':'string'}}}}}]}
        one = _DEFAULT_START + json.dumps([fn]) + _DEFAULT_END
        assert codec_interrupted_prefix(one + one + _DEFAULT_START + '[{', wire, state)['functions'] == [fn, fn]
        assert not codec_interrupted_prefix(_DEFAULT_START + '[{"name":"read_file"' + _DEFAULT_END, wire, state)['functions']
        print('strict prefixes')
        """#
        let result = await ExternalMLXEngine.runProcess(URL(fileURLWithPath: "/usr/bin/python3"), ["-c", script])
        guard case .success(let data) = result else { return XCTFail("Interrupted codecs: \(result)") }
        XCTAssertEqual(String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines), "strict prefixes")
    }
}

private final class AuditShutdownFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    func mark() { lock.lock(); value = true; lock.unlock() }
    var finished: Bool { lock.lock(); defer { lock.unlock() }; return value }
}
