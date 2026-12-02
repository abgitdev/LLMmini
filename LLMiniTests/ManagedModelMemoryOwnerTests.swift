import Foundation
import XCTest
@testable import LLMini

final class ManagedModelMemoryOwnerTests: XCTestCase {
    private let gib = ManagedModelMemoryPlan.gib
    private func model(_ name: String, bytes: Int64 = 1_000_000) -> DiscoveredModel {
        DiscoveredModel(inspection: .init(canonicalURL: URL(fileURLWithPath: "/fixture/\(name)"),
            format: .gguf, architecture: nil, kind: .llm, capabilities: .init(), weightLayout: nil,
            sizeBytes: bytes, incompatibilities: [], preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true))
    }
    private func graniteConfiguration() -> [String: Any] {
        ["model_type": "granite", "architectures": ["GraniteForCausalLM"],
         "num_hidden_layers": 40, "hidden_size": 4_096, "intermediate_size": 12_800,
         "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 100_352,
         "max_position_embeddings": 131_072, "dtype": "bfloat16", "torch_dtype": "bfloat16",
         "quantization": ["bits": 4, "group_size": 64, "mode": "affine"],
         "quantization_config": ["bits": 4, "group_size": 64, "mode": "affine"]]
    }
    private func withGraniteInspection(configuration: [String: Any]? = nil,
        architecture: String = "granite", bytes: Int64 = 4_945_853_970,
        _ body: (ModelPackageInspection) throws -> Void) throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("GraniteMemory-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try JSONSerialization.data(withJSONObject: configuration ?? graniteConfiguration())
            .write(to: root.appendingPathComponent("config.json"))
        try body(.init(canonicalURL: root, format: .mlxSafetensors,
            architecture: architecture, kind: .llm, capabilities: .init(), weightLayout: nil,
            sizeBytes: bytes, incompatibilities: [], preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true))
    }
    func testGranite8DenseGeometryGetsIndependentConservativeKVAndScratchReserves() throws {
        try withGraniteInspection { inspection in
            let plan = try ManagedModelMemoryPlan.read(for: inspection)
            XCTAssertEqual(plan.identifier, "granite42-8b-text-4096-estimate-v1")
            XCTAssertEqual(plan.estimatedWeightBytes, 4_945_853_970 + 32 * 1_024 * 1_024)
            let elementsPerToken: UInt64 = 40 * 2 * 8 * 128
            let fullFP32KV = elementsPerToken * 4_096 * 4
            XCTAssertEqual(fullFP32KV, 1_342_177_280)
            XCTAssertGreaterThan(plan.maximumKVBytes, fullFP32KV + 64 * 1_024 * 1_024)
            XCTAssertEqual(plan.maximumKVBytes, 2 * gib)
            XCTAssertEqual(plan.generationScratchBytes, 3 * gib)
            XCTAssertEqual(plan.input.maximumPreparedTokens, 3_072)
            XCTAssertEqual(plan.input.maximumOutputTokens, 1_024)
            XCTAssertNoThrow(try plan.budget())
            XCTAssertThrowsError(try plan.input.validatePreparedTokenCount(3_073))
            XCTAssertThrowsError(try plan.input.validateOutput(1_025))
        }
    }
    func testGraniteMemoryProfileRefuses30BAndUnprovedGeometryEvenWithSmallWeights() throws {
        for (key, value) in [("num_hidden_layers", 64), ("intermediate_size", 32_768),
                             ("num_key_value_heads", 16), ("hidden_size", 4_097)] {
            var configuration = graniteConfiguration()
            configuration[key] = value
            try withGraniteInspection(configuration: configuration, bytes: 1_000_000) {
                XCTAssertThrowsError(try ManagedModelMemoryPlan.read(for: $0))
            }
        }
        try withGraniteInspection(bytes: Int64(6 * gib)) {
            XCTAssertThrowsError(try ManagedModelMemoryPlan.read(for: $0))
        }
    }
    func testGraniteMemoryProfileRefusesMoEWrappedConfigAndWrongNativeArchitecture() throws {
        for key in ["num_experts", "num_experts_per_tok", "num_local_experts", "moe_num_experts"] {
            var configuration = graniteConfiguration()
            configuration[key] = 1
            try withGraniteInspection(configuration: configuration) {
                XCTAssertThrowsError(try ManagedModelMemoryPlan.read(for: $0))
            }
        }
        var wrapped = graniteConfiguration()
        wrapped["text_config"] = graniteConfiguration()
        try withGraniteInspection(configuration: wrapped) {
            XCTAssertThrowsError(try ManagedModelMemoryPlan.read(for: $0))
        }
        try withGraniteInspection(architecture: "granitemoe") {
            XCTAssertThrowsError(try ManagedModelMemoryPlan.read(for: $0))
        }
    }
    func testGraniteMemoryProfileRejectsMalformedNumericAndQuantizationDeclarations() throws {
        let invalid: [(String, Any)] = [("num_hidden_layers", true), ("num_hidden_layers", 40.5),
            ("num_attention_heads", "32"), ("dtype", "float64"),
            ("quantization", ["bits": 8, "group_size": 64, "mode": "affine"]),
            ("quantization_config", ["bits": 4, "group_size": 128, "mode": "affine"])]
        for (key, value) in invalid {
            var configuration = graniteConfiguration()
            configuration[key] = value
            try withGraniteInspection(configuration: configuration) {
                XCTAssertThrowsError(try ManagedModelMemoryPlan.read(for: $0))
            }
        }
    }
    @MainActor func testGraniteProfileStillRequiresFreshAggregateMemoryAdmission() throws {
        try withGraniteInspection { inspection in
            let granite = DiscoveredModel(inspection: inspection)
            let ample = try ManagedModelMemoryOwner(physicalBytes: 64 * gib,
                recommendedWorkingSetBytes: 48 * gib, usedPhysicalBytes: { 0 })
            XCTAssertNoThrow(try ample.enterComparisonMode(models: [.primary: granite, .secondary: model("other")]))
            try ample.leaveComparisonMode()
            let pressured = try ManagedModelMemoryOwner(physicalBytes: 64 * gib,
                recommendedWorkingSetBytes: 48 * gib, usedPhysicalBytes: { 63 * 1_073_741_824 })
            XCTAssertThrowsError(try pressured.enterComparisonMode(models: [.primary: granite, .secondary: model("other")]))
            XCTAssertFalse(pressured.isComparisonMode)
            XCTAssertEqual(pressured.ledger.reservedBytes, 0)
        }
    }
    func testSharedContextScalesKVAndScratchButKeepsAnswerAndWeights() throws {
        try withGraniteInspection { inspection in
            let base = try ManagedModelMemoryPlan.read(for: inspection)
            let large = try ManagedModelMemoryPlan.read(for: inspection, sequenceTokens: 16_384)
            XCTAssertEqual(large.identifier, "granite42-8b-text-16384-estimate-v1")
            XCTAssertEqual(large.input.maximumSequenceTokens, 16_384)
            XCTAssertEqual(large.input.maximumOutputTokens, 1_024)
            XCTAssertEqual(large.maximumKVBytes, base.maximumKVBytes * 4)
            XCTAssertEqual(large.generationScratchBytes, base.generationScratchBytes + 3 * gib / 4)
            XCTAssertEqual(large.estimatedWeightBytes, base.estimatedWeightBytes)
            XCTAssertNotEqual(large.configurationFingerprint, base.configurationFingerprint)
            XCTAssertThrowsError(try ManagedModelMemoryPlan.read(for: inspection, sequenceTokens: 12_000))
        }
    }
    @MainActor func testComparisonContextIsTheLargestStepThisMacFits() throws {
        let large = try ManagedModelMemoryOwner(physicalBytes: 128 * gib,
            recommendedWorkingSetBytes: 96 * gib, usedPhysicalBytes: { 0 })
        try large.enterComparisonMode(models: [.primary: model("a"), .secondary: model("b")])
        XCTAssertEqual(large.plannedSequenceTokens, 32_768)
        try large.leaveComparisonMode()
        XCTAssertEqual(large.plannedSequenceTokens, 4_096)
        let small = try ManagedModelMemoryOwner(physicalBytes: 16 * gib,
            recommendedWorkingSetBytes: 12 * gib, usedPhysicalBytes: { 0 })
        if (try? small.enterComparisonMode(models: [.primary: model("a"), .secondary: model("b")])) != nil {
            XCTAssertLessThan(small.plannedSequenceTokens, 32_768)
        }
    }
    @MainActor func testUnavailableAggregateTelemetryPreservesExplicitPrimaryLegacyOnly() throws {
        let owner = try ManagedModelMemoryOwner(physicalBytes: 32 * gib,
            recommendedWorkingSetBytes: nil, usedPhysicalBytes: { nil })
        let primary = try owner.bridge(for: .primary)
        let secondary = try owner.bridge(for: .secondary)
        XCTAssertNoThrow(try primary.validateMode(lease: nil))
        XCTAssertThrowsError(try secondary.validateMode(lease: nil))
        XCTAssertThrowsError(try owner.enterComparisonMode(models: [.primary: model("a"), .secondary: model("b")]))
        XCTAssertFalse(owner.isComparisonMode)
        XCTAssertEqual(owner.ledger.reservedBytes, 0)
    }
    @MainActor func testComparisonModeHasExactTwoModelsAndCannotImplicitlyDowngrade() throws {
        let owner = try ManagedModelMemoryOwner(physicalBytes: 64 * gib,
            recommendedWorkingSetBytes: 48 * gib, usedPhysicalBytes: { 0 })
        let primary = try owner.bridge(for: .primary)
        let secondary = try owner.bridge(for: .secondary)
        XCTAssertThrowsError(try owner.enterComparisonMode(models: [.primary: model("a")]))
        XCTAssertThrowsError(try owner.enterComparisonMode(models: [.primary: model("a"), .secondary: model("a")]))
        try owner.enterComparisonMode(models: [.primary: model("a"), .secondary: model("b")])
        XCTAssertThrowsError(try primary.validateMode(lease: nil))
        XCTAssertThrowsError(try secondary.validateMode(lease: nil))
        XCTAssertThrowsError(try owner.validatePlannedModel(slot: .secondary, modelIdentifier: "/fixture/a"))
        XCTAssertNoThrow(try owner.validatePlannedModel(slot: .secondary, modelIdentifier: "/fixture/b"))
        try owner.leaveComparisonMode()
        XCTAssertNoThrow(try primary.validateMode(lease: nil))
        XCTAssertThrowsError(try secondary.validateMode(lease: nil))
    }
    @MainActor func testFreshFreeMemoryAndAggregatePeakAreSeparateRefusals() throws {
        let unavailable = try ManagedModelMemoryOwner(physicalBytes: 64 * gib,
            recommendedWorkingSetBytes: 48 * gib, usedPhysicalBytes: { 63 * 1_073_741_824 })
        XCTAssertThrowsError(try unavailable.enterComparisonMode(models: [.primary: model("a"), .secondary: model("b")]))
        let small = try ManagedModelMemoryOwner(physicalBytes: 32 * gib,
            recommendedWorkingSetBytes: 24 * gib, usedPhysicalBytes: { 0 })
        XCTAssertThrowsError(try small.enterComparisonMode(models: [
            .primary: model("a", bytes: Int64(15 * gib)), .secondary: model("b", bytes: Int64(15 * gib))]))
        XCTAssertFalse(small.isComparisonMode)
        XCTAssertEqual(small.ledger.reservedBytes, 0)
    }
    @MainActor func testWarningBlocksNewComparisonWithoutMutatingPrimaryMode() throws {
        let owner = try ManagedModelMemoryOwner(physicalBytes: 64 * gib,
            recommendedWorkingSetBytes: 48 * gib, usedPhysicalBytes: { 0 })
        owner.noteMemoryPressure(true)
        XCTAssertThrowsError(try owner.enterComparisonMode(models: [.primary: model("a"), .secondary: model("b")]))
        XCTAssertFalse(owner.isComparisonMode)
        owner.noteMemoryPressure(false)
        XCTAssertNoThrow(try owner.enterComparisonMode(models: [.primary: model("a"), .secondary: model("b")]))
    }
    @MainActor func testOneEngineBridgePerSlotCannotBeReissued() throws {
        let owner = try ManagedModelMemoryOwner(physicalBytes: 64 * gib,
            recommendedWorkingSetBytes: 48 * gib, usedPhysicalBytes: { 0 })
        _ = try owner.bridge(for: .primary)
        XCTAssertThrowsError(try owner.bridge(for: .primary))
        XCTAssertNoThrow(try owner.bridge(for: .secondary))
    }
}

extension ManagedModelMemoryOwnerTests {
    func testP1BPreparedManagedPrecheckIsPureAndRevisionCannotBorrowAnotherSnapshot() throws {
        try withGraniteInspection { inspection in
            let model = DiscoveredModel(inspection: inspection)
            let original = try ManagedModelMemoryPlan.precheck(model: model)
            let estimate = ModelLoadMemory.estimate(model: model, context: 8_192)
            XCTAssertEqual(model.preparedMetadata.managedGeometry, .granite8B)
            let config = inspection.canonicalURL.appendingPathComponent("config.json")
            let bytes = try Data(contentsOf: config)
            try FileManager.default.removeItem(at: config)
            for _ in 0..<100 {
                XCTAssertEqual(try ManagedModelMemoryPlan.precheck(model: model).configurationFingerprint, original.configurationFingerprint)
                XCTAssertEqual(ModelLoadMemory.estimate(model: model, context: 8_192), estimate)
            }
            try bytes.write(to: config)
            var metadata = PreparedModelMetadata.prepare(at: inspection.canonicalURL, format: .mlxSafetensors)
            XCTAssertNotEqual(metadata.revision, inspection.preparedMetadata.revision, "Inode/ctime binding survives identical config bytes")
            metadata.revision += "-another-snapshot"
            let other = ModelPackageInspection(canonicalURL: inspection.canonicalURL, format: inspection.format,
                architecture: inspection.architecture, kind: inspection.kind, capabilities: inspection.capabilities,
                weightLayout: nil, sizeBytes: inspection.sizeBytes, incompatibilities: [], preOpensThinking: false,
                directEntryCount: 1, isModelPackage: true, preparedMetadata: metadata)
            XCTAssertNotEqual(try ManagedModelMemoryPlan.read(for: other).configurationFingerprint, original.configurationFingerprint)
            XCTAssertEqual(try original.sharingSequenceBudget().preparedRevision, original.preparedRevision)
        }
    }
}


extension ManagedModelMemoryOwnerTests {
    @MainActor
    func testP1BConfirmedLoadPlanCannotBorrowAnotherModelOrPreparedRevision() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("p1b-plan-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let previous = UserDefaults.standard.object(forKey: ModelMemoryPolicy.key)
        UserDefaults.standard.set(ModelMemoryPolicy.balanced.rawValue, forKey: ModelMemoryPolicy.key)
        defer { UserDefaults.standard.set(previous, forKey: ModelMemoryPolicy.key) }
        try JSONSerialization.data(withJSONObject: graniteConfiguration()).write(to: root.appendingPathComponent("config.json"))
        let inspection = ModelPackageInspection(canonicalURL: root, format: .mlxSafetensors, architecture: "granite", kind: .llm,
            capabilities: .init(contextWindow: 131_072), weightLayout: nil, sizeBytes: 1024, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 1, isModelPackage: true)
        let model = DiscoveredModel(inspection: inspection)
        let plan = try await ModelLoadMemory.plan(model: model, confirmation: { _ in .loadAnyway },
            physical: 64 * gib, used: 64 * gib)
        XCTAssertTrue(plan.overcommit)
        XCTAssertEqual(plan.modelIdentifier, model.id)
        XCTAssertEqual(plan.preparedRevision, model.preparedMetadata.revision)
        XCTAssertNoThrow(try plan.validateFreshHeadroom(model: model, physical: 64 * gib, used: 64 * gib))
        let handle = try FileHandle(forWritingTo: root.appendingPathComponent("config.json"))
        try handle.seekToEnd(); try handle.write(contentsOf: Data([32])); try handle.close()
        let fresh = ModelPackageInspection(canonicalURL: root, format: .mlxSafetensors, architecture: "granite", kind: .llm,
            capabilities: model.capabilities, weightLayout: nil, sizeBytes: 1024, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 1, isModelPackage: true)
        XCTAssertThrowsError(try plan.validateFreshHeadroom(model: DiscoveredModel(inspection: fresh), physical: 64 * gib, used: 0))
        let other = ModelPackageInspection(canonicalURL: root.appendingPathComponent("other"), format: .mlxSafetensors,
            architecture: "granite", kind: .llm, capabilities: model.capabilities, weightLayout: nil, sizeBytes: 1024,
            incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true,
            preparedMetadata: model.preparedMetadata)
        XCTAssertThrowsError(try plan.validateFreshHeadroom(model: DiscoveredModel(inspection: other), physical: 64 * gib, used: 0))
    }
}
