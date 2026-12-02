import Foundation
import AppKit
import llama
import XCTest
@testable import LLMini

final class Build290ReviewPerformanceTests: XCTestCase {
    func testQa28PresentationEstimateRetainsPublishedGeometryWhenSourceDisappears() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("PublishedGeometry-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let config = root.appendingPathComponent("config.json")
        try Data(#"{"num_hidden_layers":4,"num_attention_heads":8,"num_key_value_heads":4,"head_dim":128}"#.utf8).write(to: config)
        let model = DiscoveredModel(inspection: .init(canonicalURL: root, format: .mlxSafetensors,
            architecture: "llama", kind: .llm, capabilities: .init(contextWindow: 32_768),
            weightLayout: nil, sizeBytes: 1_024, incompatibilities: [], preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true))
        let before = try XCTUnwrap(ModelLoadMemory.estimate(model: model, context: 8_192).kvPerToken)
        try FileManager.default.removeItem(at: config)
        XCTAssertEqual(ModelLoadMemory.estimate(model: model, context: 8_192).kvPerToken, before,
            "A published model row must not reopen package metadata while rendering")
    }

    private func qa28GGUF(tensors: UInt64 = 0, metadata: [(String, UInt32, Data)]) -> Data {
        var bytes = Data("GGUF".utf8)
        bytes += qa28Integer(UInt32(3)); bytes += qa28Integer(tensors); bytes += qa28Integer(UInt64(metadata.count))
        for (key, type, value) in metadata { bytes += qa28String(key); bytes += qa28Integer(type); bytes += value }
        return bytes
    }
    private func qa28Integer<T: FixedWidthInteger>(_ value: T) -> Data {
        var value = value.littleEndian
        return withUnsafeBytes(of: &value) { Data($0) }
    }
    private func qa28String(_ text: String) -> Data { qa28Integer(UInt64(text.utf8.count)) + Data(text.utf8) }

    func testQa28GGUFPrevalidationCoversAllScalarAndFlatArrayTypes() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("TypedGGUF-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("test.gguf")
        let widths: [UInt32: Int] = [0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8]
        var entries: [(String, UInt32, Data)] = []
        for (type, width) in widths.sorted(by: { $0.key < $1.key }) {
            let value = Data(repeating: type == 7 ? 255 : 0, count: width)
            entries.append(("scalar\(type)", type, value))
            entries.append(("array\(type)", 9, qa28Integer(type) + qa28Integer(UInt64(2)) + value + value))
        }
        entries.append(("string", 8, qa28String("Unicode \u{301}🙂")))
        entries.append(("tokenizer.ggml.tokens", 9, qa28Integer(UInt32(8)) + qa28Integer(UInt64(2)) + qa28String("a") + qa28String("🙂")))
        let data = qa28GGUF(metadata: entries); try data.write(to: file)
        let validated = try GGUFValidatedMetadata.read(at: file)
        XCTAssertEqual(validated.bytes, data); XCTAssertEqual(validated.payloadBytes, 0)
        XCTAssertEqual(validated.identity.size, Int64(data.count))
    }

    func testQa28GGUFRejectsTypedTruncationNestedArraysAndAggregateAllocation() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("BadTypedGGUF-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("test.gguf")
        let invalid: [[(String, UInt32, Data)]] = [
            [("a", 13, Data())],
            [("a", 9, qa28Integer(UInt32(9)) + qa28Integer(UInt64(1)))],
            [("", 0, Data([0]))],
            [("a", 0, Data([0])), ("a", 0, Data([0]))],
            [("general.alignment", 8, qa28String("32"))],
            [("general.alignment", 4, qa28Integer(UInt32(3)))],
            [("a", 8, qa28Integer(UInt64.max))],
            [("a", 9, qa28Integer(UInt32(10)) + qa28Integer(UInt64.max))],
            [("a", 9, qa28Integer(UInt32(8)) + qa28Integer(UInt64(3)) + qa28String("only one"))],
        ]
        for entries in invalid {
            try qa28GGUF(metadata: entries).write(to: file)
            XCTAssertThrowsError(try GGUFValidatedMetadata.read(at: file))
        }
        // A string's charge is twice its length (snapshot plus native copy):
        // 130 MiB passes the 256 MiB cap only on its first half.
        let prefix = qa28GGUF(metadata: [("a", 8, qa28Integer(UInt64(130 * 1_024 * 1_024)))])
        try prefix.write(to: file)
        let handle = try FileHandle(forWritingTo: file); defer { try? handle.close() }
        try handle.truncate(atOffset: UInt64(prefix.count) + 130 * 1_024 * 1_024)
        XCTAssertThrowsError(try GGUFValidatedMetadata.read(at: file)) {
            XCTAssertEqual($0 as? GGUFValidatedMetadata.Failure, .budget)
        }
    }

    func testQa28GGUFLargeSparseTensorDoesNotCountPayloadAgainstMetadataBudget() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("SparseTypedGGUF-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("test.gguf")
        var data = qa28GGUF(tensors: 1, metadata: [("general.alignment", 4, qa28Integer(UInt32(64)))])
        data += qa28String("weight"); data += qa28Integer(UInt32(1)); data += qa28Integer(UInt64(2_147_483_648))
        data += qa28Integer(UInt32(0)); data += qa28Integer(UInt64(0))
        while data.count % 64 != 0 { data.append(0) }
        try data.write(to: file)
        let handle = try FileHandle(forWritingTo: file); defer { try? handle.close() }
        try handle.truncate(atOffset: UInt64(data.count) + 8 * 1_024 * 1_024 * 1_024)
        let valid = try GGUFValidatedMetadata.read(at: file, requirePayload: true)
        XCTAssertEqual(valid.bytes.count, data.count)
        XCTAssertEqual(valid.payloadBytes, 8 * 1_024 * 1_024 * 1_024)
        try handle.truncate(atOffset: UInt64(data.count))
        XCTAssertThrowsError(try GGUFValidatedMetadata.read(at: file, requirePayload: true))
        XCTAssertNoThrow(try GGUFValidatedMetadata.read(at: file))
    }

    func testQa28GGUFNativeLoaderCancellationOwnsCallbackAndReturnedModel() throws {
        let cancel = GGUFLoadCancellation()
        var freed: [UInt] = []
        XCTAssertThrowsError(try GGUFNativeModelLoad.load(url: URL(fileURLWithPath: "/injected"), cancellation: cancel,
            loader: { _, parameters in
                let callback = parameters.progress_callback
                let raw = UInt(bitPattern: parameters.progress_callback_user_data)
                XCTAssertTrue(DispatchQueue.global().sync { callback?(0.5, UnsafeMutableRawPointer(bitPattern: raw)) == true })
                cancel.cancel()
                XCTAssertFalse(DispatchQueue.global().sync { callback?(0.7, UnsafeMutableRawPointer(bitPattern: raw)) == true })
                return OpaquePointer(bitPattern: 123)
            }, free: { freed.append(UInt(bitPattern: $0)) })) { XCTAssertTrue($0 is CancellationError) }
        XCTAssertEqual(freed, [123])
        var invoked = false
        XCTAssertThrowsError(try GGUFNativeModelLoad.load(url: URL(fileURLWithPath: "/injected"), cancellation: cancel,
            loader: { _, _ in invoked = true; return nil }, free: { _ in XCTFail("No allocated model") })) {
                XCTAssertTrue($0 is CancellationError)
            }
        XCTAssertFalse(invoked)
        XCTAssertThrowsError(try GGUFNativeModelLoad.load(url: URL(fileURLWithPath: "/injected"), cancellation: GGUFLoadCancellation(),
            loader: { _, _ in nil }, free: { _ in XCTFail("No allocated model") })) { XCTAssertFalse($0 is CancellationError) }
    }

    func testQa28CardTraversalHasOneGlobalBudgetAndStableCompleteOrdering() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("CardBudget-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let files = try (0..<24).map { i -> URL in
            let directory = root.appendingPathComponent("d\(i)")
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let file = directory.appendingPathComponent("README.md")
            try Data("# Sampling\ntemperature=0.3".utf8).write(to: file)
            return file
        }
        var count = 0
        let bounded = ModelCardSampling.discover(at: root, maximumEntries: 7, maximumCards: 32, next: {
            defer { count += 1 }; return count < files.count ? files[count] : nil
        })
        XCTAssertFalse(bounded.complete); XCTAssertTrue(bounded.files.isEmpty)
        XCTAssertEqual(bounded.visitedEntries, 7); XCTAssertEqual(count, 8)
        func scan(_ input: [URL]) -> ModelCardSampling.Discovery {
            var i = 0
            return ModelCardSampling.discover(at: root, maximumEntries: 32, maximumCards: 32, next: {
                defer { i += 1 }; return i < input.count ? input[i] : nil
            })
        }
        XCTAssertEqual(scan(files).files, scan(files.reversed()).files)
        XCTAssertTrue(scan(files).complete)
        XCTAssertTrue(ModelCardSampling.read(at: root).entries.isEmpty)
        XCTAssertTrue(ModelCardSampling.read(at: root).notes.contains { $0.contains("incomplete") })
    }

    func testQa28CancelledCardTraversalDoesNotConsumeAnotherEntry() async throws {
        let task = Task.detached {
            withUnsafeCurrentTask { $0?.cancel() }
            var calls = 0
            let result = ModelCardSampling.discover(at: URL(fileURLWithPath: "/unused"), next: { calls += 1; return nil })
            return (result.complete, calls)
        }
        let result = await task.value
        XCTAssertFalse(result.0); XCTAssertEqual(result.1, 0)
    }

    func testQa28SameSizeRestoredDateConfigAndCardsRefreshPreparedValues() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("PreparedGeometry-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let config = root.appendingPathComponent("config.json"), card = root.appendingPathComponent("README.md")
        let first = #"{"model_type":"llama","num_hidden_layers":4,"num_attention_heads":8,"num_key_value_heads":4,"head_dim":128,"model_file":"a.py"}"#
        try Data(first.utf8).write(to: config)
        try Data("# Sampling\ntemperature=0.3".utf8).write(to: card)
        let date = Date(timeIntervalSince1970: 1_700_000_000)
        for file in [config, card] { try FileManager.default.setAttributes([.modificationDate: date], ofItemAtPath: file.path) }
        let a = DiscoveredModel(inspection: try await ModelPackageProbe.probe(at: root))
        let rate = try XCTUnwrap(a.preparedMetadata.kvPerToken)
        let second = first.replacingOccurrences(of: "layers\":4", with: "layers\":8").replacingOccurrences(of: "a.py", with: "b.py")
        XCTAssertEqual(first.utf8.count, second.utf8.count)
        try Data(second.utf8).write(to: config)
        try Data("# Sampling\ntemperature=0.8".utf8).write(to: card)
        for file in [config, card] { try FileManager.default.setAttributes([.modificationDate: date], ofItemAtPath: file.path) }
        let b = DiscoveredModel(inspection: try await ModelPackageProbe.probe(at: root))
        XCTAssertEqual(b.preparedMetadata.kvPerToken, rate * 2)
        XCTAssertNotEqual(a.preparedMetadata.revision, b.preparedMetadata.revision)
        XCTAssertNotEqual(a.preparedMetadata.configurationIdentity, b.preparedMetadata.configurationIdentity)
        XCTAssertEqual(a.preparedMetadata.loader, .modelFile("a.py"))
        XCTAssertEqual(b.preparedMetadata.loader, .modelFile("b.py"))
        XCTAssertEqual(a.cardSampling.entries.first?.value, 0.3)
        XCTAssertEqual(b.cardSampling.entries.first?.value, 0.8)
        try FileManager.default.removeItem(at: config)
        try FileManager.default.removeItem(at: card)
        for _ in 0..<100 {
            XCTAssertEqual(ModelLoadMemory.estimate(model: a, context: 8_192).kvPerToken, rate)
            XCTAssertEqual(ModelLoadMemory.nativeAttentionHeadCount(model: a), 8)
            XCTAssertEqual(a.preparedMetadata.loader, .modelFile("a.py"))
        }
    }

    func testFullLibraryScanMeasurementsWithoutLoadingWeights() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["LLMINI_SAMPLING_AUDIT_ROOT"],
              let output = environment["LLMINI_SAMPLING_SCAN_OUTPUT"] else { return }
        let scanner = FileSystemModelCatalogScanner()
        var seconds: [Double] = []
        var models: [DiscoveredModel] = []
        for _ in 0..<2 {
            let start = ContinuousClock.now
            models = try await scanner.scan(roots: [URL(fileURLWithPath: root)]).models
            let duration = start.duration(to: .now).components
            seconds.append(Double(duration.seconds) + Double(duration.attoseconds) / 1e18)
        }
        XCTAssertEqual(models.count, 34)
        let record: [String: Any] = ["modelCount": models.count, "scanSeconds": seconds]
        try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys, .prettyPrinted])
            .write(to: URL(fileURLWithPath: output))
    }
    @MainActor
    func testMainActorConstructionCopiesPreparedMetadataAndChangedCardsInvalidateCaches() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("MetadataReview290-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try #"{"model_type":"fixture"}"#.write(to: root.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        let card = root.appendingPathComponent("README.md")
        try "# Sampling\ntemperature=0.3".write(to: card, atomically: true, encoding: .utf8)
        let initial = try await ModelPackageProbe.probe(at: root)
        let model = DiscoveredModel(inspection: initial)
        XCTAssertEqual(model.automaticSampling(agent: true, thinking: true).values.temperature, 0.3)
        try "# Sampling\ntemperature=0.8".write(to: card, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.modificationDate: Date().addingTimeInterval(2)], ofItemAtPath: card.path)
        // These are the actual MainActor constructor/refresh calls used while
        // loading. The changed file cannot affect their immutable snapshot.
        for _ in 0..<100 {
            XCTAssertEqual(DiscoveredModel(inspection: initial).cardSampling, initial.samplingMetadata.card)
            XCTAssertEqual(model.refreshed(with: initial).automaticSampling(agent: true, thinking: true).values.temperature, 0.3)
        }
        let refreshed = DiscoveredModel(inspection: try await ModelPackageProbe.probe(at: root))
        XCTAssertEqual(refreshed.automaticSampling(agent: true, thinking: true).values.temperature, 0.8)
        let nested = root.appendingPathComponent("docs")
        try FileManager.default.createDirectory(at: nested, withIntermediateDirectories: true)
        try "# Sampling\nmin_p=0.2".write(to: nested.appendingPathComponent("MODEL_CARD.md"), atomically: true, encoding: .utf8)
        let added = DiscoveredModel(inspection: try await ModelPackageProbe.probe(at: root))
        XCTAssertEqual(added.automaticSampling(agent: true, thinking: true).values.minP, 0.2)
        try FileManager.default.removeItem(at: card)
        let removed = DiscoveredModel(inspection: try await ModelPackageProbe.probe(at: root))
        XCTAssertEqual(removed.automaticSampling(agent: true, thinking: true).values.temperature, 1)
        XCTAssertEqual(removed.automaticSampling(agent: true, thinking: true).values.minP, 0.2)
    }

    func testGGUFMetadataCacheInvalidatesSameSizeFileWhenModificationDateChanges() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("GGUFCacheReview290-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("fixture.gguf")
        func write(_ value: Float) throws {
            var data = Data("GGUF".utf8)
            func u32(_ v: UInt32) { var n = v.littleEndian; withUnsafeBytes(of: &n) { data.append(contentsOf: $0) } }
            func u64(_ v: UInt64) { var n = v.littleEndian; withUnsafeBytes(of: &n) { data.append(contentsOf: $0) } }
            func string(_ s: String) { u64(UInt64(s.utf8.count)); data.append(contentsOf: s.utf8) }
            u32(3); u64(0); u64(1)
            string("general.sampling.temp"); u32(6); u32(value.bitPattern)
            try data.write(to: file)
        }
        try write(0.6)
        let first = try await ModelPackageProbe.probe(at: root)
        XCTAssertEqual(first.samplingMetadata.gguf.temperature, 0.6)
        try write(0.8)
        try FileManager.default.setAttributes([.modificationDate: Date().addingTimeInterval(2)], ofItemAtPath: file.path)
        let second = try await ModelPackageProbe.probe(at: root)
        XCTAssertEqual(second.samplingMetadata.gguf.temperature, 0.8)
    }

}


private final class P1ANativeEvents: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [String] = []
    func add(_ value: String) { lock.withLock { storage.append(value) } }
    var values: [String] { lock.withLock { storage } }
}

extension Build290ReviewPerformanceTests {
    private func p1aThread(_ action: @escaping @Sendable () -> Void) {
        let done = DispatchSemaphore(value: 0)
        let thread = Thread { action(); done.signal() }
        thread.qualityOfService = .userInteractive
        thread.start()
        XCTAssertEqual(done.wait(timeout: .now() + 5), .success)
    }

    func testGGUFPartialFailureAndCrossThreadCancellationFreeEveryAcquiredAllocation() throws {
        for cancelStage in 0...4 {
            let events = P1ANativeEvents()
            let cancellation = GGUFLoadCancellation()
            func run() throws {
                let owner = GGUFNativeLoadOwner(cancellation: cancellation, release: .init(
                    model: { _ in events.add("model") }, context: { _ in events.add("context") },
                    batch: { _ in events.add("batch") }))
                if cancelStage == 0 { p1aThread { cancellation.cancel() } }
                _ = try owner.acquireModel {
                    if cancelStage == 1 { self.p1aThread { cancellation.cancel() } }
                    return OpaquePointer(bitPattern: 1)
                }
                _ = try owner.acquireContext {
                    if cancelStage == 2 { self.p1aThread { cancellation.cancel() } }
                    return OpaquePointer(bitPattern: 2)
                }
                _ = try owner.acquireVocab {
                    if cancelStage == 3 { self.p1aThread { cancellation.cancel() } }
                    return OpaquePointer(bitPattern: 3)
                }
                try owner.acquireBatch {
                    self.p1aThread { cancellation.cancel() }
                    return OpaquePointer(bitPattern: 4)
                }
                _ = try owner.transfer()
            }
            XCTAssertThrowsError(try run()) { XCTAssertTrue($0 is CancellationError) }
            let expected = cancelStage == 0 ? [] : (cancelStage == 1 ? ["model"] : (cancelStage == 4 ? ["batch", "context", "model"] : ["context", "model"]))
            XCTAssertEqual(events.values, expected, "cancel stage \(cancelStage)")
        }
    }

    func testGGUFNilVocabContextAndBatchFailuresUseTheSameOwner() throws {
        for stage in 0...3 {
            let events = P1ANativeEvents()
            func run() throws {
                let owner = GGUFNativeLoadOwner(cancellation: .init(), release: .init(
                    model: { _ in events.add("model") }, context: { _ in events.add("context") }, batch: { _ in events.add("batch") }))
                _ = try owner.acquireModel { stage == 0 ? nil : OpaquePointer(bitPattern: 1) }
                _ = try owner.acquireContext { stage == 1 ? nil : OpaquePointer(bitPattern: 2) }
                _ = try owner.acquireVocab { stage == 2 ? nil : OpaquePointer(bitPattern: 3) }
                try owner.acquireBatch { nil }
            }
            XCTAssertThrowsError(try run())
            XCTAssertEqual(events.values, stage == 0 ? [] : (stage == 1 ? ["model"] : ["context", "model"]))
        }
    }

    func testGGUFOneTimeHandoffKeepsCallbackAliveUntilContextAndBatchAreFreed() throws {
        let events = P1ANativeEvents()
        weak var weakCancellation: GGUFLoadCancellation?
        var resources: GGUFNativeResources?
        var callback: ggml_abort_callback?
        var raw: UInt = 0
        do {
            let cancellation = GGUFLoadCancellation(); weakCancellation = cancellation
            let params = cancellation.installingAbortCallback(in: GGUFNativeLoadOwner.contextParameters())
            callback = params.abort_callback; raw = UInt(bitPattern: params.abort_callback_data)
            let owner = GGUFNativeLoadOwner(cancellation: cancellation, release: .init(
                model: { _ in events.add("model") }, context: { _ in events.add("context") },
                batch: { _ in events.add("batch") }))
            _ = try owner.acquireModel { OpaquePointer(bitPattern: 1) }
            _ = try owner.acquireContext { OpaquePointer(bitPattern: 2) }
            _ = try owner.acquireVocab { OpaquePointer(bitPattern: 3) }
            try owner.acquireBatch { OpaquePointer(bitPattern: 4) }
            resources = try owner.transfer()
            XCTAssertThrowsError(try owner.transfer())
            XCTAssertThrowsError(try owner.acquireModel { XCTFail("Transferred owner cannot allocate"); return nil })
        }
        XCTAssertTrue(events.values.isEmpty)
        let invoke = try XCTUnwrap(callback)
        let address = raw
        p1aThread { XCTAssertFalse(invoke(UnsafeMutableRawPointer(bitPattern: address))) }
        try XCTUnwrap(weakCancellation).cancel()
        p1aThread { XCTAssertTrue(invoke(UnsafeMutableRawPointer(bitPattern: address))) }
        XCTAssertNotNil(resources)
        resources = nil
        XCTAssertNil(weakCancellation)
        XCTAssertEqual(events.values, ["batch", "context", "model"])
    }

    func testGGUFModelCallbackActuallyRunsOnAnotherThreadAndCleansReturnedModel() {
        let cancellation = GGUFLoadCancellation()
        let events = P1ANativeEvents()
        let original = pthread_self()
        XCTAssertThrowsError(try GGUFNativeModelLoad.load(url: URL(fileURLWithPath: "/injected"), cancellation: cancellation,
            loader: { _, parameters in
                let invoke = parameters.progress_callback!
                let address = UInt(bitPattern: parameters.progress_callback_user_data)
                self.p1aThread {
                    XCTAssertNotEqual(pthread_self(), original)
                    XCTAssertTrue(invoke(0.1, UnsafeMutableRawPointer(bitPattern: address)))
                    cancellation.cancel()
                    XCTAssertFalse(invoke(0.2, UnsafeMutableRawPointer(bitPattern: address)))
                }
                return OpaquePointer(bitPattern: 1)
            }, free: { _ in events.add("model") })) { XCTAssertTrue($0 is CancellationError) }
        XCTAssertEqual(events.values, ["model"])
    }
}

extension Build290ReviewPerformanceTests {
    private final class P1CRootReads: @unchecked Sendable {
        private let lock = NSLock()
        private var countStorage = 0
        private var mainStorage = false
        let release = DispatchSemaphore(value: 0)
        func record() { lock.withLock { countStorage += 1; mainStorage = mainStorage || Thread.isMainThread } }
        var count: Int { lock.withLock { countStorage } }
        var onMain: Bool { lock.withLock { mainStorage } }
    }

    @MainActor
    func testP1CPresentationRootCoalescesOffMainReadsAndAdmissionWinsAgainstBlockedOldSnapshot() async throws {
        let entered = expectation(description: "root read blocked"), reads = P1CRootReads()
        let cache = ProjectFolderPresentation(observesVolumes: false, read: { path in
            reads.record(); entered.fulfill(); reads.release.wait()
            return .available(path: path, isWritable: true)
        })
        let path = TestFixtureDirectory.root.appendingPathComponent("p1c-root-\(UUID())").path
        for _ in 0..<100 { XCTAssertEqual(cache.status(path), .none) }
        defer { reads.release.signal() }
        await fulfillment(of: [entered], timeout: 5)
        XCTAssertEqual(reads.count, 1); XCTAssertFalse(reads.onMain)
        let fresh = ProjectFolderSelection.Status.unavailable(path: path, reason: "replacement is unavailable")
        cache.replaceFromAdmission(path, status: fresh)
        for _ in 0..<100 { XCTAssertEqual(cache.status(path), fresh) }
        reads.release.signal(); await cache.waitForIdle()
        XCTAssertEqual(cache.status(path), fresh, "An older blocked display read cannot overwrite fresh admission")
        XCTAssertEqual(reads.count, 1)
    }

    @MainActor
    func testP1CPresentationRootsBoundWorkersAndJoinInvalidatedVolumeReads() async throws {
        let entered = expectation(description: "bounded readers"), reads = P1CRootReads()
        entered.expectedFulfillmentCount = 4
        let cache = ProjectFolderPresentation(observesVolumes: false, read: { path in
            reads.record(); entered.fulfill(); reads.release.wait()
            return .available(path: path, isWritable: true)
        })
        for index in 0..<12 { XCTAssertEqual(cache.status("/p1c-test-root-\(index)"), .none) }
        defer { for _ in 0..<4 { reads.release.signal() } }
        await fulfillment(of: [entered], timeout: 5)
        XCTAssertEqual(reads.count, 4); XCTAssertFalse(reads.onMain)
        cache.invalidate()
        var joined = false
        let join = Task { await cache.waitForIdle(); joined = true }
        await Task.yield(); XCTAssertFalse(joined)
        for _ in 0..<4 { reads.release.signal() }
        await join.value
        XCTAssertEqual(reads.count, 4, "Invalidated queued roots must never start filesystem reads")
    }

    @MainActor
    func testP1CPresentationVolumeEventsInvalidateAndFreshAdmissionRefreshesEveryAlias() async throws {
        let center = NotificationCenter(), reads = P1CRootReads()
        let cache = ProjectFolderPresentation(notificationCenter: center, read: { path in
            reads.record(); return .available(path: path, isWritable: true)
        })
        let root = "/p1c-canonical-root", alias = "/p1c-alias-root"
        cache.replaceFromAdmission(alias, status: .available(path: root, isWritable: true))
        cache.replaceFromAdmission(root, status: .available(path: root, isWritable: true))
        cache.replaceFromAdmission(root, status: .denied(path: root, reason: "fresh refusal"))
        XCTAssertEqual(cache.status(alias), .denied(path: root, reason: "fresh refusal"))
        for event in [NSWorkspace.didMountNotification, NSWorkspace.didUnmountNotification, NSWorkspace.didRenameVolumeNotification] {
            center.post(name: event, object: nil)
            await Task.yield()
            _ = cache.status(root); await cache.waitForIdle()
            XCTAssertEqual(cache.status(root), .available(path: root, isWritable: true))
        }
        XCTAssertEqual(reads.count, 3)
    }

    func testP1CCardDepthAndGlobalBudgetsNeverPublishPartialRecommendations() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("p1c-cards-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("# Sampling\ntemperature=0.3".utf8).write(to: root.appendingPathComponent("README.md"))
        let nested = root.appendingPathComponent("one/two/three/four")
        try FileManager.default.createDirectory(at: nested, withIntermediateDirectories: true)
        try Data("# Sampling\ntemperature=0.9".utf8).write(to: nested.appendingPathComponent("README.md"))
        let discovery = ModelCardSampling.discover(at: root)
        XCTAssertFalse(discovery.complete)
        XCTAssertTrue(discovery.files.isEmpty)
        let read = ModelCardSampling.read(at: root)
        XCTAssertTrue(read.entries.isEmpty)
        XCTAssertNil(read.resolve(agent: false, thinking: false).values.temperature)
        XCTAssertTrue(read.notes.contains { $0.contains("incomplete") })
        try FileManager.default.removeItem(at: root.appendingPathComponent("one"))
        var calls = 0
        let bounded = ModelCardSampling.discover(at: root, maximumEntries: 3, next: {
            calls += 1; return root.appendingPathComponent("README.md")
        })
        XCTAssertEqual(calls, 4); XCTAssertEqual(bounded.visitedEntries, 3)
        XCTAssertFalse(bounded.complete); XCTAssertTrue(bounded.files.isEmpty)
    }

    func testP1CCardDirectoryReplacementCannotBorrowUnchangedHardLinkedFiles() throws {
        let parent = TestFixtureDirectory.root.appendingPathComponent("p1c-card-replace-\(UUID())")
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: parent) }
        for replaceRoot in [false, true] {
            let root = parent.appendingPathComponent(UUID().uuidString)
            let directory = replaceRoot ? root : root.appendingPathComponent("nested")
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let card = directory.appendingPathComponent("README.md")
            try Data("# Sampling\ntemperature=0.3".utf8).write(to: card)
            let identity = try BoundedFileReader.identity(at: card)
            let result = ModelCardSampling.read(at: root, afterDiscovery: {
                let old = parent.appendingPathComponent("old-\(UUID())")
                try! FileManager.default.moveItem(at: directory, to: old)
                try! FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
                try! FileManager.default.linkItem(at: old.appendingPathComponent("README.md"), to: card)
            })
            XCTAssertTrue(identity.matchesContents(of: try BoundedFileReader.identity(at: card)))
            XCTAssertTrue(result.entries.isEmpty, "Same card bytes and paths cannot lend authority to a replacement tree")
            XCTAssertTrue(result.notes.contains { $0.contains("changed") })
            let fresh = ModelCardSampling.read(at: root)
            XCTAssertEqual(fresh.resolve(agent: false, thinking: false).values.temperature, 0.3)
        }
    }

    func testP1CCardReadCancellationAndUnreadableOrReplacedEntriesGiveNoRecommendation() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("p1c-card-cancel-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let card = root.appendingPathComponent("README.md")
        try Data("# Sampling\ntemperature=0.3".utf8).write(to: card)
        let cancelled = await Task.detached {
            ModelCardSampling.read(at: root, afterDiscovery: { withUnsafeCurrentTask { $0?.cancel() } })
        }.value
        XCTAssertTrue(cancelled.entries.isEmpty)
        let removed = ModelCardSampling.read(at: root, afterDiscovery: { try! FileManager.default.removeItem(at: card) })
        XCTAssertTrue(removed.entries.isEmpty)
        XCTAssertFalse(removed.notes.isEmpty)
    }

    private func p1bGGUF(shape: [UInt64] = [256], type: UInt32 = 0, offset: UInt64 = 0,
                         name: String = "weight", extra: [(String, UInt32, Data)] = []) -> Data {
        var data = qa28GGUF(tensors: 1, metadata: [
            ("general.architecture", 8, qa28String("llama")),
            ("llama.block_count", 4, qa28Integer(UInt32(1))),
            ("llama.context_length", 4, qa28Integer(UInt32(128))),
            ("llama.embedding_length", 4, qa28Integer(UInt32(8))),
            ("llama.attention.head_count", 4, qa28Integer(UInt32(2))),
            ("llama.attention.head_count_kv", 4, qa28Integer(UInt32(2)))
        ] + extra)
        data += qa28String(name); data += qa28Integer(UInt32(shape.count))
        for dimension in shape { data += qa28Integer(dimension) }
        data += qa28Integer(type); data += qa28Integer(offset)
        while data.count % 32 != 0 { data.append(0) }
        data += Data(repeating: 0, count: 4096)
        return data
    }
    private func p1bGGUFRoot() throws -> URL {
        let root = TestFixtureDirectory.root.appendingPathComponent("p1b-gguf-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    func testP1BDescriptorCorpusRejectsUnsafeShapesNamesTypesOffsetsAndEveryTruncation() throws {
        let root = try p1bGGUFRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("model.gguf")
        var invalid = [p1bGGUF(shape: [1, 1, 1, 1, 1]), p1bGGUF(shape: [.max]),
            p1bGGUF(shape: [UInt64(Int64.max), 2, 0]), p1bGGUF(shape: [UInt64(Int64.max)]),
            p1bGGUF(shape: [1], type: 2)]
        // Quantized rows must align to their native block width; zero dimensions
        // remain permitted when their intermediate strides are representable.
        invalid += [p1bGGUF(offset: 32), p1bGGUF(offset: .max), p1bGGUF(name: "w\0alias"), p1bGGUF(name: String(repeating: "a", count: 64)),
                    p1bGGUF(extra: [("k\0alias", 4, qa28Integer(UInt32(1)))]),
                    p1bGGUF(extra: [("split.count", 4, qa28Integer(UInt32(2)))]),
                    p1bGGUF(extra: [("general.alignment", 4, qa28Integer(UInt32(0)))])]
        for type: UInt32 in [4, 5, 31, 32, 33, 36, 37, 38, 43, .max] { invalid.append(p1bGGUF(type: type)) }
        for bytes in invalid {
            try bytes.write(to: file)
            XCTAssertThrowsError(try GGUFValidatedMetadata.read(at: file, requirePayload: true))
        }
        let good = p1bGGUF(shape: [1])
        try good.write(to: file)
        let header = try GGUFValidatedMetadata.read(at: file)
        let minimum = Int(header.payloadOffset + 4)
        for length in 0..<minimum {
            try good.prefix(length).write(to: file)
            XCTAssertThrowsError(try GGUFValidatedMetadata.read(at: file, requirePayload: true), "truncated at \(length)")
        }
        // The final tensor need not include trailing alignment padding.
        try good.prefix(minimum).write(to: file)
        XCTAssertNoThrow(try GGUFValidatedMetadata.read(at: file, requirePayload: true))
    }

    func testP1BValidTensorTypesReachRealNativeMetadataAndFrozenHeaderSurvivesMutation() throws {
        let root = try p1bGGUFRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("model.gguf")
        for type: UInt32 in [0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 34, 35, 39, 40, 41, 42] {
            try p1bGGUF(type: type).write(to: file)
            let validated = try GGUFValidatedMetadata.read(at: file, requirePayload: true)
            let shape = try GGUFContextMetadataReader.shape(validated: validated, model: nil)
            XCTAssertEqual(shape.trainingContextTokens, 128, "native type \(type)")
        }
        let bytes = p1bGGUF()
        try bytes.write(to: file)
        let frozen = try GGUFValidatedMetadata.read(at: file)
        let handle = try FileHandle(forWritingTo: file)
        try handle.write(contentsOf: Data(repeating: 0xFF, count: bytes.count)); try handle.close()
        XCTAssertThrowsError(try GGUFValidatedMetadata.read(at: file))
        XCTAssertEqual(try GGUFContextMetadataReader.shape(validated: frozen, model: nil).trainingContextTokens, 128)
    }

    func testP1BSplitDescriptorsAreOrderedAggregateBoundAndClosedOnFailureOrRelease() throws {
        let root = try p1bGGUFRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let a = root.appendingPathComponent("model-00001-of-00002.gguf"), b = root.appendingPathComponent("model-00002-of-00002.gguf")
        func shard(_ index: UInt16) -> Data { p1bGGUF(extra: [("split.count", 2, qa28Integer(UInt16(2))), ("split.no", 2, qa28Integer(index))]) }
        try shard(0).write(to: a); try shard(1).write(to: b)
        try Data("unrelated".utf8).write(to: root.appendingPathComponent("other.gguf"))
        var owner: GGUFValidatedFiles? = try .open(primary: b)
        XCTAssertEqual(owner?.files.map(\.url), [a, b])
        let descriptors = try XCTUnwrap(owner?.files.map(\.descriptor))
        XCTAssertNoThrow(try owner?.validateUnchanged())
        try shard(0).write(to: a, options: .atomic)
        XCTAssertThrowsError(try owner?.validateUnchanged())
        owner = nil
        for descriptor in descriptors { XCTAssertEqual(fcntl(descriptor, F_GETFD), -1); XCTAssertEqual(errno, EBADF) }
        try FileManager.default.removeItem(at: b)
        XCTAssertThrowsError(try GGUFValidatedFiles.open(primary: a))
        try shard(0).write(to: b)
        XCTAssertThrowsError(try GGUFValidatedFiles.open(primary: a))
        // Each file charges a little over twice its string: two fit the cap, three do not.
        let large = Int(GGUFValidatedMetadata.maximumAllocationBytes / 16 * 3)
        let budget = p1bGGUF(extra: [("large", 8, qa28Integer(UInt64(large)) + Data(repeating: 97, count: large))])
        try budget.write(to: root.appendingPathComponent("budget.gguf"))
        let validated = try GGUFValidatedMetadata.read(at: root.appendingPathComponent("budget.gguf"))
        XCTAssertNoThrow(try GGUFValidatedMetadata.validateAggregate([validated, validated]))
        XCTAssertThrowsError(try GGUFValidatedMetadata.validateAggregate([validated, validated, validated]))
        for index: UInt16 in 0..<3 {
            let shard = p1bGGUF(extra: [("split.count", 2, qa28Integer(UInt16(3))), ("split.no", 2, qa28Integer(index)),
                ("large", 8, qa28Integer(UInt64(large)) + Data(repeating: 97, count: large))])
            try shard.write(to: root.appendingPathComponent(String(format: "budget-%05d-of-00003.gguf", Int(index) + 1)))
        }
        XCTAssertThrowsError(try GGUFValidatedFiles.open(primary: root.appendingPathComponent("budget-00001-of-00003.gguf"))) {
            XCTAssertEqual($0 as? GGUFValidatedMetadata.Failure, .budget)
        }
    }

    func testP1BProjectorCapabilitiesRequireTypedValidatedSnapshot() async throws {
        let root = try p1bGGUFRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let projector = root.appendingPathComponent("mmproj.gguf")
        let bytes = p1bGGUF(extra: [("clip.has_vision_encoder", 7, Data([1])), ("clip.has_audio_encoder", 7, Data([0]))])
        try bytes.write(to: projector)
        let frozen = try GGUFValidatedMetadata.read(at: projector)
        XCTAssertTrue(frozen.projectorVision); XCTAssertFalse(frozen.projectorAudio)
        try p1bGGUF(extra: [("clip.has_vision_encoder", 8, qa28String("not a bool"))]).write(to: projector)
        XCTAssertThrowsError(try GGUFValidatedMetadata.read(at: projector))
        XCTAssertTrue(frozen.projectorVision)
        let probed = try await ModelPackageProbe.probe(at: root)
        XCTAssertNotEqual(probed.capabilities.visionInput, .declared, "Malformed projector bytes must not reach the unchecked mtmd path")
    }
}

final class GGUFIdleWakeupRegressionTests: XCTestCase {
    private func wakeups() throws -> UInt64 {
        var usage = rusage_info_v0()
        let result = withUnsafeMutablePointer(to: &usage) { pointer in
            pointer.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
                proc_pid_rusage(getpid(), RUSAGE_INFO_V0, $0)
            }
        }
        XCTAssertEqual(result, 0)
        return usage.ri_pkg_idle_wkups + usage.ri_interrupt_wkups
    }

    private func wakeupRate() async throws -> Double {
        let before = try wakeups(), start = ContinuousClock.now
        try await Task.sleep(for: .seconds(1))
        let seconds = ContextInspectionRecorder.seconds(start.duration(to: .now))
        return Double(try wakeups() - before) / seconds
    }

    private func assertQuiet(_ state: String, baseline: Double) async throws {
        let rate = try await wakeupRate()
        print("P2F_GGUF_WAKEUPS state=\(state) wakeups_per_second=\(rate) baseline=\(baseline)")
        XCTAssertLessThan(rate - baseline, 60, "No 5 ms Metal residency worker should survive in \(state)")
    }

    func testNativeMetalBackendIsQuietWhileIdleAndAfterRepeatedUnloadWithoutWeights() async throws {
        // Other native UI specimens can leave display-link wakeups in a shared
        // host. Measure the backend's contribution; the dedicated run also
        // requires absolute quiet, without subtracting that host baseline.
        let baseline = try await wakeupRate()
        let isolated = getenv("LLMINI_GGUF_ISOLATED_WAKEUPS") != nil
        print("P2F_GGUF_BASELINE wakeups_per_second=\(baseline) isolated=\(isolated)")
        if isolated { XCTAssertLessThan(baseline, 60) }
        GGUFBackendLifetime.initializeOnce()
        XCTAssertNotNil(getenv("GGML_METAL_NO_RESIDENCY"), "Configure the device before native discovery")
        for cycle in 0..<2 {
            guard let backend = GGUFBackendLifetime._makeMetalBackendForTesting() else {
                return XCTFail("This arm64 fixture requires the native Metal backend")
            }
            try await Task.sleep(for: .milliseconds(100))
            do { try await assertQuiet("loaded-idle-\(cycle)", baseline: isolated ? 0 : baseline) }
            catch { GGUFBackendLifetime._freeBackendForTesting(backend); throw error }
            GGUFBackendLifetime._freeBackendForTesting(backend)
            try await assertQuiet("after-unload-\(cycle)", baseline: isolated ? 0 : baseline)
        }
    }
}
