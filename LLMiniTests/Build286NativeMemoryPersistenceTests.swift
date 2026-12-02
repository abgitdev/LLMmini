import Foundation
import XCTest
@testable import LLMini

final class Build286NativeMemoryPersistenceTests: XCTestCase {
    @MainActor
    private func settings(_ change: (ChatThread) -> Void = { _ in }) -> ChatGenerationSettings {
        let thread = ChatThread()
        thread.kvCacheMode = .off
        thread.kvGroupSize = 64
        thread.quantizedKVStart = 0
        thread.maxKVSize = 0
        change(thread)
        return ChatGenerationSettings(thread: thread)
    }

    private func roundTrip(_ state: AgentRuntime.AgentState) throws -> AgentRuntime.AgentState {
        try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
    }

    @MainActor
    func testAutomaticPrecisionSurvivesPersistenceWithoutChangingUserSettingsOrCommittedTools() throws {
        let requested = settings()
        var original = AgentRuntime.AgentState(task: "Build the requested calculator")
        original.currentStep = 7
        let call = AgentRuntime.ToolCall(name: "terminal", arguments: ["command": .string("swift test")])
        let result = AgentRuntime.ToolResult(callID: call.id, toolName: call.name,
            content: "34 tests passed", error: nil, startedAt: Date(timeIntervalSince1970: 100),
            finishedAt: Date(timeIntervalSince1970: 101), attempt: 1, wasTruncated: false)
        original.contextState.prepare(call)
        original.contextState.record(result)
        original.toolHistory = [result]
        original.nativeMemoryAdaptationStorage = try XCTUnwrap(AgentRuntime.NativeMemoryAdaptation(
            modelIdentifier: "local/model-4bit", settings: requested, effectiveKVBits: 8))

        let restored = try roundTrip(original)
        XCTAssertEqual(restored, original)
        XCTAssertEqual(restored.id, original.id)
        XCTAssertEqual(restored.currentStep, 7)
        XCTAssertEqual(restored.toolHistory.map(\.callID), [call.id])
        XCTAssertEqual(restored.contextState.exchanges, original.contextState.exchanges)
        XCTAssertEqual(restored.nativeMemoryAdaptationStorage?.restoredBits(
            modelIdentifier: "local/model-4bit", settings: requested), 8)
        XCTAssertEqual(requested.kvCacheMode, .off,
            "A run-local recovery must not overwrite the person's saved chat choice")
    }

    @MainActor
    func testLegacySnapshotWithoutAdaptationDecodesAndDoesNotInventCompression() throws {
        let original = AgentRuntime.AgentState(task: "Continue the existing project")
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(original)) as? [String: Any])
        object.removeValue(forKey: "nativeMemoryAdaptationStorage")
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self,
            from: JSONSerialization.data(withJSONObject: object))
        XCTAssertNil(restored.nativeMemoryAdaptationStorage)
        XCTAssertEqual(restored, original)
    }

    @MainActor
    func testRestorationRequiresSameModelAndEveryCacheSetting() throws {
        let requested = settings()
        let adaptation = try XCTUnwrap(AgentRuntime.NativeMemoryAdaptation(
            modelIdentifier: "model-a", settings: requested, effectiveKVBits: 8))
        XCTAssertNil(adaptation.restoredBits(modelIdentifier: "model-b", settings: requested))
        let changes: [(String, (ChatThread) -> Void)] = [
            ("4-bit", { $0.kvCacheMode = .quantized4Bit }),
            ("8-bit", { $0.kvCacheMode = .quantized8Bit }),
            ("group", { $0.kvGroupSize = 128 }),
            ("start", { $0.quantizedKVStart = 512 }),
            ("window", { $0.maxKVSize = 8_192 }),
        ]
        for (label, change) in changes {
            XCTAssertNil(adaptation.restoredBits(modelIdentifier: "model-a", settings: settings(change)), label)
        }
        XCTAssertEqual(adaptation.restoredBits(modelIdentifier: "model-a", settings: requested), 8)
    }

    @MainActor
    func testSamplingChangesDoNotEraseMemoryRecoveryForTheSameCacheRequest() throws {
        let adaptation = try XCTUnwrap(AgentRuntime.NativeMemoryAdaptation(
            modelIdentifier: "model-a", settings: settings(), effectiveKVBits: 8))
        let changed = settings {
            $0.temperature = 0.6
            $0.topP = 0.95
            $0.topK = 20
            $0.seed = 42
        }
        XCTAssertEqual(adaptation.restoredBits(modelIdentifier: "model-a", settings: changed), 8)
    }

    @MainActor
    func testOnlyAutomaticEightBitRecoveryCanBeRecorded() {
        let requested = settings()
        let unsupported: [Int?] = [nil, 4, 16, 0]
        for bits in unsupported {
            XCTAssertNil(AgentRuntime.NativeMemoryAdaptation(
                modelIdentifier: "model-a", settings: requested, effectiveKVBits: bits))
        }
        let explicitModes: [KVCacheMode] = [.quantized4Bit, .quantized8Bit]
        for mode in explicitModes {
            XCTAssertNil(AgentRuntime.NativeMemoryAdaptation(modelIdentifier: "model-a",
                settings: settings { $0.kvCacheMode = mode }, effectiveKVBits: 8))
        }
    }

    @MainActor
    func testDecodedUnsupportedPrecisionIsNotRestored() throws {
        let requested = settings()
        let adaptation = try XCTUnwrap(AgentRuntime.NativeMemoryAdaptation(
            modelIdentifier: "model-a", settings: requested, effectiveKVBits: 8))
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(adaptation)) as? [String: Any])
        object["effectiveKVBits"] = 4
        let decoded = try JSONDecoder().decode(AgentRuntime.NativeMemoryAdaptation.self,
            from: JSONSerialization.data(withJSONObject: object))
        XCTAssertNil(decoded.restoredBits(modelIdentifier: "model-a", settings: requested))
    }
}
