// Pure and negative observer tests; no actual model or native worker.
import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

final class RealCompactPreparedInputObservationTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    func testRecordPreservesActualTokensShapeAndBackendSpecificFormattedBytes() throws {
        for backend in [RealCompactPreparedInputObservation.Backend.mlx, .gguf] {
            let recorder = Collector()
            let registration = try make(backend, recorder: recorder)
            let formatted = backend == .gguf ? Data("<actual>\nΩ\n".utf8) : nil
            try record(registration, tokens: [17, -1, 93], shape: [1, 3], formatted: formatted)
            let first = try XCTUnwrap(recorder.snapshot().first)
            XCTAssertEqual(first.backend, backend)
            XCTAssertEqual(first.ordinal, 1)
            XCTAssertEqual(first.preparedTokenIDs, [17, -1, 93])
            XCTAssertEqual(first.preparedTokenShape, [1, 3])
            XCTAssertEqual(first.formattedPromptUTF8, formatted)
            XCTAssertEqual(first.packageFingerprint, String(repeating: "a", count: 64))
            XCTAssertFalse(first.hasMedia)
        }
    }

    func testExactEightCaptureBoundAndNoCallbackForNinth() throws {
        let collector = Collector(); let registration = try make(.mlx, recorder: collector)
        for _ in 0..<8 { try record(registration) }
        XCTAssertThrowsError(try record(registration)) {
            XCTAssertEqual($0 as? RealCompactPreparedInputError, .captureBound)
        }
        XCTAssertEqual(collector.snapshot().map(\.ordinal), Array(1...8))
        XCTAssertThrowsError(try registration.requireValid())
    }

    func testCallbackFailurePoisonsRegistrationAndCannotBecomeAnotherPreparedPass() throws {
        let collector = Collector()
        let registration = try RealCompactPreparedInputRegistration(backend: .mlx, modelIdentifier: "/owned/model",
            packageFingerprint: String(repeating: "a", count: 64)) { value in
                collector.append(value)
                throw CallbackFailure()
            }
        XCTAssertThrowsError(try record(registration)) { XCTAssertTrue($0 is CallbackFailure) }
        XCTAssertThrowsError(try record(registration)) {
            XCTAssertEqual($0 as? RealCompactPreparedInputError, .staleRegistration)
        }
        XCTAssertEqual(collector.snapshot().map(\.ordinal), [1])
    }

    func testLifecycleInvalidationReleasesCallbackAndRefusesFutureCapture() throws {
        var marker: Marker? = Marker()
        weak var retained = marker
        let registration = try RealCompactPreparedInputRegistration(backend: .mlx, modelIdentifier: "/owned/model",
            packageFingerprint: String(repeating: "a", count: 64)) { [owned = marker!] _ in _ = owned }
        marker = nil
        XCTAssertNotNil(retained)
        registration.invalidate()
        XCTAssertNil(retained)
        XCTAssertThrowsError(try record(registration)) {
            XCTAssertEqual($0 as? RealCompactPreparedInputError, .staleRegistration)
        }
    }

    func testMalformedShapeMediaBackendAndPayloadBoundsRefuseBeforeCallback() throws {
        let collector = Collector()
        for variant in 0..<7 {
            let registration = try make(.mlx, recorder: collector)
            XCTAssertThrowsError(try registration.record(
                logicalInputJSON: variant == 0 ? Data(repeating: 32, count: 128 * 1024 + 1) : logical,
                toolSchemaJSON: "[]", toolNames: [],
                preparedTokenIDs: variant == 1 ? [] : (variant == 2 ? Array(repeating: 1, count: 32769) : [3]),
                preparedTokenShape: variant == 3 ? [2] : (variant == 4 ? [32768, 32768, 32768, 32768] : [1]),
                formattedPromptUTF8: variant == 5 ? Data("unexpected".utf8) : nil,
                hasMedia: variant == 6))
            XCTAssertThrowsError(try registration.requireValid())
        }
        XCTAssertTrue(collector.snapshot().isEmpty)
        let gguf = try make(.gguf, recorder: collector)
        XCTAssertThrowsError(try record(gguf, formatted: nil))
        XCTAssertTrue(collector.snapshot().isEmpty)
    }

    func testWrongLogicalToolsCannotBeBoundToAnotherPreparedSchema() throws {
        let collector = Collector(); let registration = try make(.mlx, recorder: collector)
        let oneTool = #"[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}]"#
        XCTAssertThrowsError(try registration.record(logicalInputJSON: logical, toolSchemaJSON: oneTool,
            toolNames: ["read_file"], preparedTokenIDs: [1], preparedTokenShape: [1], formattedPromptUTF8: nil, hasMedia: false))
        XCTAssertTrue(collector.snapshot().isEmpty)
    }

    func testCallbackCanInspectAndInvalidateWithoutDeadlockAndNestedCaptureIsRefused() throws {
        let box = RegistrationBox()
        let registration = try RealCompactPreparedInputRegistration(backend: .mlx, modelIdentifier: "/owned/model",
            packageFingerprint: String(repeating: "a", count: 64)) { _ in
                guard let own = box.get() else { throw CallbackFailure() }
                try own.requireValid()
                do {
                    try own.record(logicalInputJSON: Data(#"{"systemPrompt":"s","messages":[],"tools":[]}"#.utf8),
                        toolSchemaJSON: "[]", toolNames: [], preparedTokenIDs: [1], preparedTokenShape: [1],
                        formattedPromptUTF8: nil, hasMedia: false)
                    throw CallbackFailure()
                } catch RealCompactPreparedInputError.staleRegistration {
                    own.invalidate()
                }
            }
        box.set(registration)
        XCTAssertThrowsError(try record(registration)) {
            XCTAssertEqual($0 as? RealCompactPreparedInputError, .staleRegistration)
        }
        XCTAssertThrowsError(try registration.requireValid())
        box.set(nil)
    }

    func testActualTaskCancellationBeforeCaptureNeverInvokesCallback() async throws {
        let collector = Collector(); let registration = try make(.mlx, recorder: collector)
        let worker = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            do {
                try registration.record(logicalInputJSON: Data(#"{"systemPrompt":"s","messages":[],"tools":[]}"#.utf8),
                    toolSchemaJSON: "[]", toolNames: [], preparedTokenIDs: [1], preparedTokenShape: [1],
                    formattedPromptUTF8: nil, hasMedia: false)
                return false
            } catch is CancellationError { return true }
            catch { return false }
        }
        let refused = await worker.value
        XCTAssertTrue(refused)
        XCTAssertTrue(collector.snapshot().isEmpty)
    }

    func testCallbackTaskCancellationRefusesSuccessAndPoisonsTheSharedRegistration() async throws {
        let collector = Collector()
        let registration = try RealCompactPreparedInputRegistration(backend: .mlx, modelIdentifier: "/owned/model",
            packageFingerprint: String(repeating: "a", count: 64)) { value in
                collector.append(value)
                withUnsafeCurrentTask { $0?.cancel() }
            }
        let worker = Task {
            do {
                try registration.record(logicalInputJSON: Data(#"{"systemPrompt":"s","messages":[],"tools":[]}"#.utf8),
                    toolSchemaJSON: "[]", toolNames: [], preparedTokenIDs: [1], preparedTokenShape: [1],
                    formattedPromptUTF8: nil, hasMedia: false)
                return false
            } catch is CancellationError { return true }
            catch { return false }
        }
        let refused = await worker.value
        XCTAssertTrue(refused)
        XCTAssertThrowsError(try registration.requireValid())
        XCTAssertEqual(collector.snapshot().count, 1)
    }

    func testMLXLogicalEncodingKeepsRoleTextCallArgumentsAndResultIdentity() throws {
        let call = ToolCall(function: .init(name: "read_file", arguments: ["path": "owned/a.receipt"] as [String: any Sendable]), id: "real-call")
        let source = "literal Ω\n<tool> stays data"
        let messages: [Chat.Message] = [.system("exact system"), .user(source),
            .assistant("", toolCalls: [call]), .tool("actual result", id: "real-call")]
        let data = try RealCompactPreparedInputEncoding.mlx(system: "exact system", messages: messages,
            schemaJSON: "[]", additionalContext: ["enable_thinking": false], parameters: .init(maxTokens: 128, temperature: 0),
            thinkingEnabled: false, reasoningStrength: .none)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let encoded = try XCTUnwrap(object["messages"] as? [[String: Any]])
        XCTAssertEqual(encoded.compactMap { $0["role"] as? String }, ["system", "user", "assistant", "tool"])
        XCTAssertEqual(encoded[1]["content"] as? String, source)
        let calls = try XCTUnwrap(encoded[2]["tool_calls"] as? [[String: Any]])
        XCTAssertEqual(calls.first?["id"] as? String, "real-call")
        let function = try XCTUnwrap(calls.first?["function"] as? [String: Any])
        XCTAssertEqual((function["arguments"] as? [String: String])?["path"], "owned/a.receipt")
        XCTAssertEqual(encoded[3]["tool_call_id"] as? String, "real-call")
        XCTAssertEqual((object["additionalContext"] as? [String: Bool])?["enable_thinking"], false)
    }

    func testGGUFLogicalEncodingKeepsExactOptionsAndRefusesUnsupportedMedia() throws {
        let messages: [GGUFChatMessage] = [.init(role: "system", content: "same system"),
            .init(role: "assistant", content: "call", recipient: "read_file"),
            .init(role: "tool", content: "actual result", name: "read_file")]
        let options = GGUFPromptOptions(reasoningStrength: .low, tools: nil, finalAnswerOnly: true,
            declaredReasoningStrengths: [.low], cacheEpoch: 77)
        let data = try RealCompactPreparedInputEncoding.gguf(messages: messages, temperature: 0, topP: 1, topK: 0,
            requestedOutputTokens: 2048, actualOutputLimit: 2048, options: options)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(object["systemPrompt"] as? String, "same system")
        XCTAssertEqual(object["cacheEpoch"] as? Int, 77)
        XCTAssertEqual(object["finalAnswerOnly"] as? Bool, true)
        XCTAssertEqual(object["toolPromptPresent"] as? Bool, false)
        let encoded = try XCTUnwrap(object["messages"] as? [[String: Any]])
        XCTAssertEqual(encoded[1]["recipient"] as? String, "read_file")
        XCTAssertEqual(encoded[2]["name"] as? String, "read_file")
        XCTAssertThrowsError(try RealCompactPreparedInputEncoding.gguf(
            messages: messages + [.init(role: "user", content: "media", mediaData: [Data([1])])],
            temperature: 0, topP: 1, topK: 0, requestedOutputTokens: 1, actualOutputLimit: 1, options: options))
    }

    @MainActor
    func testNoLoadedProviderAndSubstitutedStreamsCannotInstallActualObservation() async throws {
        for kind in 0..<3 {
            let engine = LLMEngine()
            if kind == 1 { engine._installGGUFTestingRuntime { _, _, _, _ in AsyncThrowingStream { $0.finish() } } }
            if kind == 2 { engine._installMLXFullHistoryTestingRuntime { _, _, _ in AsyncThrowingStream { $0.finish() } } }
            let collector = Collector()
            do {
                try await engine._installRealCompactPreparedInputObserverForTesting { collector.append($0) }
                XCTFail("An absent or substituted provider cannot install actual observation")
            } catch {
                XCTAssertEqual(error as? RealCompactPreparedInputError, .installationUnavailable)
            }
            XCTAssertTrue(collector.snapshot().isEmpty)
            XCTAssertEqual(engine._generationStreamStartCountForTesting, 0)
            XCTAssertEqual(engine._ggufWorkerSnapshotForTesting.startedCount, 0)
        }
    }

    private var logical: Data { Data(#"{"systemPrompt":"s","messages":[],"tools":[]}"#.utf8) }
    private func make(_ backend: RealCompactPreparedInputObservation.Backend, recorder: Collector) throws -> RealCompactPreparedInputRegistration {
        try .init(backend: backend, modelIdentifier: "/owned/model", packageFingerprint: String(repeating: "a", count: 64)) {
            recorder.append($0)
        }
    }
    private func record(_ registration: RealCompactPreparedInputRegistration,
                        tokens: [Int32] = [3], shape: [Int] = [1], formatted: Data? = nil) throws {
        try registration.record(logicalInputJSON: logical, toolSchemaJSON: "[]", toolNames: [],
            preparedTokenIDs: tokens, preparedTokenShape: shape, formattedPromptUTF8: formatted, hasMedia: false)
    }
    private struct CallbackFailure: Error {}
    private final class Marker: Sendable {}
    private final class RegistrationBox: @unchecked Sendable {
        private let lock = NSLock()
        private var value: RealCompactPreparedInputRegistration?
        func set(_ value: RealCompactPreparedInputRegistration?) {
            lock.lock(); defer { lock.unlock() }; self.value = value
        }
        func get() -> RealCompactPreparedInputRegistration? {
            lock.lock(); defer { lock.unlock() }; return value
        }
    }
    private final class Collector: @unchecked Sendable {
        private let lock = NSLock()
        private var values: [RealCompactPreparedInputObservation] = []
        func append(_ value: RealCompactPreparedInputObservation) {
            lock.lock(); defer { lock.unlock() }; values.append(value)
        }
        func snapshot() -> [RealCompactPreparedInputObservation] {
            lock.lock(); defer { lock.unlock() }; return values
        }
    }
}
