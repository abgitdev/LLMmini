import Foundation
import Darwin
import XCTest
@testable import LLMini

final class MTPPackageCapabilityTests: XCTestCase {
    private func fixture(_ configuration: [String: Any]) throws -> URL {
        let root = TestFixtureDirectory.root.appendingPathComponent("mtp-capability-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        try JSONSerialization.data(withJSONObject: configuration).write(to: root.appendingPathComponent("config.json"))
        return root
    }

    private func weights(_ names: [String], in root: URL) throws {
        var header: [String: Any] = [:]
        for (index, name) in names.enumerated() {
            header[name] = ["dtype": "F32", "shape": [1], "data_offsets": [index * 4, index * 4 + 4]]
        }
        let metadata = try JSONSerialization.data(withJSONObject: header)
        var count = UInt64(metadata.count).littleEndian
        var data = withUnsafeBytes(of: &count) { Data($0) }
        data.append(metadata)
        data.append(Data(repeating: 0, count: names.count * 4))
        try data.write(to: root.appendingPathComponent("model.safetensors"))
    }

    func testBuild293MTPInspectionHonorsCancellationBeforeReading() async throws {
        let root = try fixture(["mtp_num_hidden_layers": 1])
        let start = DispatchSemaphore(value: 0)
        let task = Task.detached {
            start.wait()
            return Result { try MTPPackageCapability.inspect(package: root) }
        }
        task.cancel(); start.signal()
        switch await task.value {
        case .success: XCTFail("Cancelled MTP inspection must not read package metadata")
        case .failure(let error): XCTAssertTrue(error is CancellationError, "\(error)")
        }
    }

    func testBuild293MTPInspectionBoundsAggregateShardMetadata() throws {
        let root = try fixture(["mtp_num_hidden_layers": 1])
        let metadata = try JSONSerialization.data(withJSONObject: ["__metadata__": ["padding": String(repeating: "x", count: 7 * 1_024 * 1_024)]])
        var count = UInt64(metadata.count).littleEndian
        var bytes = withUnsafeBytes(of: &count) { Data($0) }
        bytes.append(metadata)
        for index in 0..<5 { try bytes.write(to: root.appendingPathComponent("shard-\(index).safetensors")) }
        XCTAssertThrowsError(try MTPPackageCapability.inspect(package: root))
    }

    func testBuild293MTPInspectionRejectsFIFOConfigAndWeightHeaders() throws {
        for configurationFIFO in [true, false] {
            let root = try fixture(["mtp_num_hidden_layers": 1])
            let file = root.appendingPathComponent(configurationFIFO ? "config.json" : "model.safetensors")
            if configurationFIFO { try FileManager.default.removeItem(at: file) }
            XCTAssertEqual(mkfifo(file.path, 0o600), 0)
            XCTAssertThrowsError(try MTPPackageCapability.inspect(package: root))
        }
    }

    @MainActor func testBuild293MTPWorkerRunsOffMainAndJoinsCancellation() async throws {
        let root = try fixture(["mtp_num_hidden_layers": 1])
        let started = expectation(description: "MTP worker reached its first read")
        let release = DispatchSemaphore(value: 0)
        let task = Task { @MainActor in
            try await MTPPackageCapability.$readObserver.withValue({
                XCTAssertFalse(Thread.isMainThread)
                started.fulfill()
                release.wait()
            }) { try await MTPPackageCapability.inspectInBackground(package: root) }
        }
        defer { task.cancel(); release.signal() }
        await fulfillment(of: [started], timeout: 5)
        task.cancel(); release.signal()
        do { _ = try await task.value; XCTFail("Cancelled metadata worker must not publish") }
        catch { XCTAssertTrue(error is CancellationError, "\(error)") }
    }

    func testModelNameAndTensorNamesAloneNeverDeclareMTP() throws {
        let root = try fixture(["model_type": "unknown", "_name_or_path": "trained-mtp"])
        try weights(["mtp.layers.0.weight"], in: root)
        let result = try MTPPackageCapability.inspect(package: root)
        XCTAssertEqual(result.evidence, .notDeclared)
        XCTAssertFalse(result.runtimeAvailable)
    }

    func testConfigWithoutActualWeightsDoesNotEnableMTP() throws {
        let root = try fixture(["text_config": ["mtp_num_hidden_layers": 1]])
        try weights(["model.layers.0.self_attn.q_proj.weight"], in: root)
        let result = try MTPPackageCapability.inspect(package: root)
        XCTAssertEqual(result.evidence, .declaredWithoutMatchingWeights)
        XCTAssertEqual(result.tensorCount, 0)
        XCTAssertFalse(result.runtimeAvailable)
    }

    func testEveryConfiguredLayerNeedsActualBoundedTensorEvidence() throws {
        let root = try fixture(["num_nextn_predict_layers": 2])
        try weights(["model.mtp_layers.0.weight"], in: root)
        XCTAssertEqual(try MTPPackageCapability.inspect(package: root).evidence, .declaredWithoutMatchingWeights)
        try weights(["model.mtp_layers.0.weight", "model.mtp_layers.1.weight"], in: root)
        let result = try MTPPackageCapability.inspect(package: root)
        XCTAssertEqual(result.evidence, .declaredWithMatchingWeights)
        XCTAssertEqual(result.matchedLayers, [0, 1])
        XCTAssertEqual(result.tensorCount, 2)
        XCTAssertFalse(result.runtimeAvailable, "Tensor evidence alone must never claim a loaded runtime adapter")
    }

    func testRuntimeAvailabilityRequiresTheActuallyLoadedNativeAdapter() throws {
        let root = try fixture(["mtp_num_hidden_layers": 1])
        try weights(["mtp.layers.0.weight"], in: root)
        var capability = try MTPPackageCapability.inspect(package: root)
        XCTAssertFalse(capability.runtimeAvailable)
        capability.runtimeLoaded = true
        XCTAssertTrue(capability.runtimeAvailable)
        XCTAssertEqual(capability.runtimeReason, String(localized: "MTP head ready"))
        capability.runtimeLoaded = false
        XCTAssertFalse(capability.runtimeAvailable)
        var archived = try JSONSerialization.jsonObject(with: JSONEncoder().encode(capability)) as! [String: Any]
        archived.removeValue(forKey: "runtimeLoaded")
        let old = try JSONDecoder().decode(MTPPackageCapability.self, from: JSONSerialization.data(withJSONObject: archived))
        XCTAssertNil(old.runtimeLoaded)
        XCTAssertFalse(old.runtimeAvailable)
    }

    func testSeparateHeadIsRecognizedWithoutRequiringWeightsInTarget() throws {
        let root = try fixture(["mtp_num_hidden_layers": 1, "hidden_size": 8, "vocab_size": 32])
        let head = root.appendingPathComponent("mtp")
        try FileManager.default.createDirectory(at: head, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: ["hidden_size": 8, "vocab_size": 32])
            .write(to: head.appendingPathComponent("config.json"))
        try weights(["model.layers.0.weight"], in: head)
        let result = try MTPPackageCapability.inspect(package: root)
        XCTAssertEqual(result.evidence, .declaredWithMatchingWeights)
        XCTAssertEqual(result.matchedLayers, [0])
        XCTAssertTrue(result.separateHead)
    }

    func testSeparateHeadWithWrongDimensionsIsNotMatched() throws {
        let root = try fixture(["mtp_num_hidden_layers": 1, "hidden_size": 8])
        let head = root.appendingPathComponent("mtp")
        try FileManager.default.createDirectory(at: head, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: ["hidden_size": 16])
            .write(to: head.appendingPathComponent("config.json"))
        try weights(["layers.0.weight"], in: head)
        XCTAssertEqual(try MTPPackageCapability.inspect(package: root).evidence, .declaredWithoutMatchingWeights)
    }

    func testMissingTensorPayloadCannotPretendToBeTrainedWeights() throws {
        let root = try fixture(["num_mtp_layers": 1])
        try weights(["mtp.layers.0.weight"], in: root)
        let file = root.appendingPathComponent("model.safetensors")
        let bytes = try Data(contentsOf: file)
        try bytes.dropLast(4).write(to: file)
        XCTAssertThrowsError(try MTPPackageCapability.inspect(package: root))
    }

    func testBooleanNegativeAndUnboundedLayerCountsAreRejected() {
        for value in [true, -1, 0, 65, 1.5, "1"] as [Any] {
            XCTAssertEqual(MTPPackageCapability.declaredLayers(["mtp_num_hidden_layers": value]), 0)
        }
    }
}
