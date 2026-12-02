import XCTest
@testable import LLMini

final class ManagedGGUFContextBudgetTests: XCTestCase {
    func testBuild293GGUFMetadataRejectsLayerCountsAboveTheBoundBeforeExpansion() throws {
        XCTAssertThrowsError(try gemmaMetadataShape(layerCount: 4_097)) { error in
            guard case GGUFRuntimeError.contextSizingMetadataUnavailable = error else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
        XCTAssertEqual(try gemmaMetadataShape(layerCount: 4_096).layers.count, 4_096)
        XCTAssertThrowsError(try gemmaMetadataShape(layerCount: .max))
    }

    func testAgentNativeOutputUsesRemainingPositionsWithoutEightKOrThirtyTwoKCap() throws {
        XCTAssertEqual(try GGUFGenerationOutputPolicy.agentOutputLimit(
            requested: 0, promptPositions: 8_192, contextTokens: 65_536), 57_344)
        XCTAssertEqual(try GGUFGenerationOutputPolicy.agentOutputLimit(
            requested: Int.max, promptPositions: 8_192, contextTokens: 65_536), 57_344)
        XCTAssertEqual(try GGUFGenerationOutputPolicy.agentOutputLimit(
            requested: 512, promptPositions: 8_192, contextTokens: 65_536), 57_344)
        // Native multimodal positions can exceed the model-visible token count.
        XCTAssertEqual(try GGUFGenerationOutputPolicy.agentOutputLimit(
            requested: 4_096, promptPositions: 7_900, contextTokens: 8_192), 292)
    }

    func testAgentNativeOutputRejectsExhaustedContextAndNeverOverflowsSentinel() throws {
        XCTAssertEqual(try GGUFGenerationOutputPolicy.agentOutputLimit(
            requested: Int.max, promptPositions: 8_191, contextTokens: 8_192), 1)
        for positions in [8_192, 8_193, Int.max] {
            XCTAssertThrowsError(try GGUFGenerationOutputPolicy.agentOutputLimit(
                requested: Int.max, promptPositions: positions, contextTokens: 8_192)) { error in
                guard case GGUFRuntimeError.promptTooLong = error else {
                    return XCTFail("Unexpected error: \(error)")
                }
            }
        }
    }

    func testSignedPerLayerGGUFMetadataRetainsHeadsAndRejectsNegativeValues() {
        XCTAssertEqual(GGUFContextMetadataReader.nonnegativeValues([8, 8, 8, 8, 8, 1]), [8, 8, 8, 8, 8, 1])
        XCTAssertNil(GGUFContextMetadataReader.nonnegativeValues([8, -1]))
        XCTAssertEqual(GGUFContextMetadataReader.nonnegativeValues([48]), [48])
        XCTAssertNil(GGUFContextMetadataReader.nonnegativeValues([-1]))
    }

    func testGemmaSlidingLayersUseTheirOwnDimensionsAndAReducedFixedCache() throws {
        let shape = try gemmaMetadataShape()
        XCTAssertEqual(shape.trainingContextTokens, 262_144)
        XCTAssertEqual(shape.layers.count, 48)
        XCTAssertEqual(shape.slidingWindowTokens, 1_024)
        XCTAssertEqual(shape.layers[0], .init(headCountKV: 8, keyLength: 256, valueLength: 256, isSliding: true))
        XCTAssertEqual(shape.layers[5], .init(headCountKV: 1, keyLength: 512, valueLength: 512))
        // Every layer per token, as with full caches: 344,064 bytes.
        XCTAssertEqual(GGUFContextSizingPolicy.estimatedKVBytesPerToken(shape.layers), 344_064)
        // Reduced caches: 8 global layers per token, 40 sliding layers
        // with 1,536 cells each, as llama.cpp allocates them.
        let layout = try XCTUnwrap(GGUFContextSizingPolicy.kvLayout(shape))
        XCTAssertEqual(layout.perToken, 16_384)
        XCTAssertEqual(layout.slidingPerCell, 327_680)
        XCTAssertEqual(layout.fixedBytes, 503_316_480)
        let result = try GGUFContextSizingPolicy.select(shape: shape,
            physicalMemoryBytes: 32 * ModelLoadMemory.gib, requestedTokens: 32_768,
            memoryPolicy: .balanced)
        XCTAssertEqual(result.estimatedKVBytes, 1_040_187_392)
        XCTAssertFalse(GGUFTextPrefixReusePolicy.keepsFullSlidingWindowCache(architecture: "gemma4"))
    }

    func testMissingSlidingDimensionsKeepTheConservativeGlobalDimensions() throws {
        let shape = try gemmaMetadataShape(includeSlidingDimensions: false)
        // Still a sliding layer (fixed cells with reduced caches), with the global dimensions.
        XCTAssertEqual(shape.layers[0], .init(headCountKV: 8, keyLength: 512, valueLength: 512, isSliding: true))
        XCTAssertEqual(GGUFContextSizingPolicy.estimatedKVBytesPerToken(shape.layers), 671_744)
    }

    func testIncompleteSlidingPatternKeepsTheConservativeGlobalDimensions() throws {
        let shape = try gemmaMetadataShape(patternCount: 47)
        XCTAssertEqual(shape.layers[0], .init(headCountKV: 8, keyLength: 512, valueLength: 512))
        XCTAssertEqual(GGUFContextSizingPolicy.estimatedKVBytesPerToken(shape.layers), 671_744)
    }

    /// Writes GGUF v3 metadata by hand: the test target does not link
    /// llama.cpp, and the reader only needs the header.
    private func gemmaMetadataShape(includeSlidingDimensions: Bool = true, patternCount: Int = 48,
                                    layerCount: UInt32 = 48)
        throws -> GGUFContextModelShape {
        var entries: [(key: String, type: UInt32, value: Data)] = []
        func bytes<T: FixedWidthInteger>(_ value: T) -> Data {
            withUnsafeBytes(of: value.littleEndian) { Data($0) }
        }
        func text(_ value: String) -> Data { bytes(UInt64(value.utf8.count)) + Data(value.utf8) }
        func u32(_ key: String, _ value: UInt32) { entries.append((key, 4, bytes(value))) }
        entries.append(("general.architecture", 8, text("gemma4")))
        u32("gemma4.block_count", layerCount)
        u32("gemma4.context_length", 262_144)
        u32("gemma4.embedding_length", 3840)
        u32("gemma4.attention.head_count", 16)
        u32("gemma4.attention.key_length", 512)
        u32("gemma4.attention.value_length", 512)
        u32("gemma4.attention.sliding_window", 1024)
        if includeSlidingDimensions {
            u32("gemma4.attention.key_length_swa", 256)
            u32("gemma4.attention.value_length_swa", 256)
        }
        let heads: [Int32] = (0..<48).map { ($0 + 1) % 6 == 0 ? 1 : 8 }
        entries.append(("gemma4.attention.head_count_kv", 9,
            bytes(UInt32(5)) + bytes(UInt64(heads.count)) + heads.reduce(into: Data()) { $0 += bytes($1) }))
        let pattern: [UInt8] = (0..<patternCount).map { ($0 + 1) % 6 == 0 ? 0 : 1 }
        entries.append(("gemma4.attention.sliding_window_pattern", 9,
            bytes(UInt32(7)) + bytes(UInt64(pattern.count)) + Data(pattern)))
        var data = Data("GGUF".utf8) + bytes(UInt32(3)) + bytes(UInt64(0)) + bytes(UInt64(entries.count))
        for entry in entries { data += text(entry.key) + bytes(entry.type) + entry.value }
        while data.count % 32 != 0 { data.append(0) }
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("gguf-metadata-\(UUID().uuidString).gguf")
        defer { try? FileManager.default.removeItem(at: file) }
        try data.write(to: file)
        return try GGUFContextMetadataReader.shape(modelURL: file, model: nil)
    }

    func testAgentBudgetUsesTheActualBackendPassReserve() {
        XCTAssertEqual(GenerationPolicy.agentPassMaxTokens(0, isGGUF: true), 4096)
        XCTAssertEqual(GenerationPolicy.agentPassMaxTokens(0, isGGUF: false), 8192)
        XCTAssertEqual(GenerationPolicy.agentPassMaxTokens(2048, isGGUF: true), 2048)
        let budget = AgentContextBudget.calibrated(modelMaximumTokens: 12288,
            backendSafePrefillTokens: nil,
            generationReserveTokens: GenerationPolicy.agentPassMaxTokens(0, isGGUF: true))
        XCTAssertEqual(budget.effectivePromptTokens, 12287)
        XCTAssertFalse(budget.requiresCompaction(currentPromptTokens: 4543))
    }

    func testAutomaticEightKReserveFitsImmutablePromptWithoutCompactingEmptyHistory() throws {
        let budget = try GGUFAgentOutputBudgetPolicy.resolve(requestedOutputTokens: 0,
            immutablePromptTokens: 4_543, contextTokens: 8_192)
        XCTAssertEqual(budget.modelMaximumTokens, 8_192)
        XCTAssertEqual(budget.expectedToolOutputTokens, 0)
        XCTAssertEqual(budget.generationReserveTokens, 1)
        XCTAssertEqual(budget.effectivePromptTokens, 8_191)
        XCTAssertFalse(budget.requiresCompaction(currentPromptTokens: 4_543))
        XCTAssertFalse(budget.requiresCompaction(currentPromptTokens: 6_000))
    }

    @MainActor
    func testImmutableAdmissionAndExecutionProjectionKeepCatalogTaskAndThinkingButExcludeMutableHistory() throws {
        let tools = AgentToolbox.toolSpecs
        let catalog = try GGUFToolProtocol.instructions(for: tools)
        let task = "Create App.swift with the literal text 'prior history'."
        for thinking in [false, true] {
            let system = "Current workspace instructions\n" + catalog
                + ThinkingModePolicy.agentResponseInstruction(thinkingEnabled: thinking)
            let transcript = [GGUFChatMessage(role: "system", content: system),
                GGUFChatMessage(role: "user", content: String(repeating: "old mutable user context ", count: 3_000)),
                GGUFChatMessage(role: "assistant", content: "old mutable claimed completion"),
                GGUFChatMessage(role: "tool", content: "old mutable tool evidence"),
                GGUFChatMessage(role: "system", content: "historical system must not replace current instructions"),
                GGUFChatMessage(role: "user", content: task)]
            let immutable = ChatController.immutableGGUFAgentMessages(from: transcript, originalPrompt: task)
            XCTAssertEqual(immutable.map(\.role), ["system", "user"])
            XCTAssertEqual(immutable[0].content, system, "All tool schemas and the selected Thinking instructions stay exact")
            XCTAssertEqual(immutable[1].content, task, "The task is never shortened along with prior exchanges")
            XCTAssertFalse(immutable.contains { $0.content.contains("old mutable") })
            let submission = ChatController.immutableGGUFAgentMessages(
                from: [GGUFChatMessage(role: "system", content: system)], originalPrompt: task)
            XCTAssertEqual(submission.map(\.content), immutable.map(\.content),
                "Admission and runtime must measure the same static floor regardless of prior history size")
        }
    }

    func testAgentAdmissionReservesOnlyOneTokenAtTheActualContextLimit() throws {
        let budget = try GGUFAgentOutputBudgetPolicy.resolve(requestedOutputTokens: 4_096,
            immutablePromptTokens: 8_191, contextTokens: 8_192)
        XCTAssertEqual(budget.generationReserveTokens, 1)
        XCTAssertEqual(budget.expectedToolOutputTokens, 0)
        XCTAssertFalse(budget.requiresCompaction(currentPromptTokens: 8_191))
        XCTAssertTrue(budget.requiresCompaction(currentPromptTokens: 8_192))
        XCTAssertThrowsError(try GGUFAgentOutputBudgetPolicy.resolve(requestedOutputTokens: 0,
            immutablePromptTokens: 8_192, contextTokens: 8_192))
    }

    func testOwnerGGUFAllocatedBudgets() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_BUILD225_GGUF_BUDGETS"] == "1" else {
            throw XCTSkip("Explicit owner-package allocation measurement")
        }
        let packages = try JSONDecoder().decode([String].self,
            from: Data(try XCTUnwrap(environment["LLMINI_BUILD225_GGUF_PATHS"]).utf8))
        let output = URL(fileURLWithPath: try XCTUnwrap(environment["LLMINI_BUILD225_GGUF_OUTPUT"]))
        var receipts: [[String: Any]] = []
        for package in packages {
            let receipt = try await measurePackage(package)
            receipts.append(receipt)
        }
        try JSONSerialization.data(withJSONObject: receipts, options: [.prettyPrinted, .sortedKeys])
            .write(to: output, options: .atomic)
    }

    private func measurePackage(_ package: String) async throws -> [String: Any] {
        let runtime = try await Task.detached {
            try GGUFRuntime.load(from: URL(fileURLWithPath: package))
        }.value
        let reserve = GenerationPolicy.agentPassMaxTokens(0, isGGUF: true)
        let budget = AgentContextBudget.calibrated(modelMaximumTokens: runtime.configuredContextTokens,
            backendSafePrefillTokens: nil, generationReserveTokens: reserve)
        let tokens = try await runtime.preflight(messages: [.init(role: "user", content: "Report the current page title.")],
            maximumOutputTokens: reserve)
        XCTAssertEqual(runtime.configuredContextTokens, 12288)
        XCTAssertEqual(budget.effectivePromptTokens, 12287)
        XCTAssertLessThanOrEqual(runtime.contextSizing.estimatedKVBytes, runtime.contextSizing.safeKVBytes)
        return ["package": package, "allocatedContextTokens": runtime.configuredContextTokens,
            "weightBytes": runtime.loadedWeightBytes, "estimatedKVBytes": runtime.contextSizing.estimatedKVBytes,
            "safeKVBytes": runtime.contextSizing.safeKVBytes, "physicalMemoryBytes": ProcessInfo.processInfo.physicalMemory,
            "generationReserveTokens": reserve, "toolReserveTokens": budget.expectedToolOutputTokens,
            "effectivePromptTokens": budget.effectivePromptTokens!, "tokenizerProbeTokens": tokens]
    }
    private func sizing(training: Int, request: Int = 4096) throws -> GGUFContextSizingResult {
        try GGUFContextSizingPolicy.select(shape: .init(trainingContextTokens: training,
            modelBytes: 1_073_741_824, layers: [.init(headCountKV: 4, keyLength: 128, valueLength: 128)]),
            physicalMemoryBytes: 32 * 1_073_741_824, requestedTokens: request,
            maximumKVBytes: 1_073_741_824)
    }
    /// "Load anyway" over a window the GPU cannot hold loads the
    /// largest window that fits Metal's working set instead of failing the
    /// first decode (Xortron: 18.3 GiB weights, 131,072 tokens on 32 GB).
    func testLoadAnywayKeepsTheWindowInsideTheGPUWorkingSet() throws {
        let gib: UInt64 = 1_073_741_824
        let shape = GGUFContextModelShape(trainingContextTokens: 262_144, modelBytes: 18 * gib,
            layers: Array(repeating: .init(headCountKV: 4, keyLength: 256, valueLength: 256), count: 16))
        let reduced = try GGUFContextSizingPolicy.select(shape: shape, physicalMemoryBytes: 32 * gib,
            requestedTokens: 262_144, allowMemoryOvercommit: true, gpuWorkingSetBytes: 25 * gib)
        XCTAssertTrue(reduced.wasAutomaticallyReduced)
        XCTAssertLessThan(reduced.selectedTokens, 131_072)
        XCTAssertGreaterThanOrEqual(reduced.selectedTokens, 65_536)
        XCTAssertLessThanOrEqual(18 * gib + reduced.estimatedKVBytes + GGUFContextSizingPolicy.gpuComputeReserveBytes, 25 * gib)
        let fits = try GGUFContextSizingPolicy.select(shape: shape, physicalMemoryBytes: 32 * gib,
            requestedTokens: 32_768, allowMemoryOvercommit: true, gpuWorkingSetBytes: 25 * gib)
        XCTAssertEqual(fits.selectedTokens, 32_768)
        XCTAssertFalse(fits.wasAutomaticallyReduced)
    }
    func testSmallTrainingContextIsStillClampedForLegacyButRejectedByManagedAllocationGate() throws {
        let actual = try sizing(training: 2048)
        XCTAssertEqual(actual.selectedTokens, 2048)
        let shared = try ManagedModelInputBudget(maximumSequenceTokens: 4096, maximumOutputTokens: 1024)
        XCTAssertThrowsError(try shared.validateNativeContextTokens(actual.selectedTokens)) {
            XCTAssertEqual($0 as? ManagedModelMemoryError, .modelBudgetUnavailable)
        }
        let legacy: ManagedModelInputBudget? = nil
        XCTAssertNoThrow(try legacy?.validateNativeContextTokens(actual.selectedTokens))
    }
    func testExactManagedContextFitsLargerTrainingWindowWithoutChangingProfile() throws {
        let actual = try sizing(training: 32768)
        let shared = try ManagedModelInputBudget(maximumSequenceTokens: 4096, maximumOutputTokens: 1024)
        XCTAssertEqual(actual.selectedTokens, 4096)
        XCTAssertNoThrow(try shared.validateNativeContextTokens(actual.selectedTokens))
        XCTAssertEqual(shared.maximumPreparedTokens, 3072)
    }
    func testDifferentSelectedContextCannotBeReinterpretedAsSameSharedProfile() throws {
        let actual = try sizing(training: 32768, request: 8192)
        let shared = try ManagedModelInputBudget(maximumSequenceTokens: 4096, maximumOutputTokens: 1024)
        XCTAssertThrowsError(try shared.validateNativeContextTokens(actual.selectedTokens))
    }

    /// A NAS on 1 Gbit/s reads ~110 MB/s; mapped weights dropped under memory
    /// pressure would be read again over it in the middle of an answer.
    func testNetworkModelsAreReadIntoMemoryOnceAndLocalOnesStayMapped() throws {
        XCTAssertTrue(GGUFLoadPolicy.readsWholeModel(isLocalVolume: false))
        XCTAssertFalse(GGUFLoadPolicy.readsWholeModel(isLocalVolume: true))
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("gguf-volume-\(UUID().uuidString)")
        try Data("x".utf8).write(to: file)
        defer { try? FileManager.default.removeItem(at: file) }
        XCTAssertTrue(GGUFLoadPolicy.isLocalVolume(file), "The startup disk is local")
    }
}

extension ManagedGGUFContextBudgetTests {
    func testBuild293PlainChatOutputUsesAllRemainingPositionsAndRespectsExplicitMaximum() throws {
        for requested in [0, 24, 32768, Int.max] {
            let expected = requested > 0 ? min(requested, 57344) : 57344
            XCTAssertEqual(try GGUFGenerationOutputPolicy.outputLimit(requested: requested,
                promptPositions: 8192, contextTokens: 65536, isAgentPass: false), expected)
        }
        XCTAssertEqual(try GenerationPolicy.chatOutputLimit(requested: 0, promptTokens: 8192, contextTokens: 65536), 57344)
        XCTAssertEqual(try GenerationPolicy.chatOutputLimit(requested: 9000, promptTokens: 8000, contextTokens: 8192), 192)
        XCTAssertNil(try GenerationPolicy.chatOutputLimit(requested: 0, promptTokens: 0, contextTokens: nil))
        XCTAssertEqual(try GenerationPolicy.chatOutputLimit(requested: 24, promptTokens: 0, contextTokens: nil), 24)
        XCTAssertThrowsError(try GenerationPolicy.chatOutputLimit(requested: 0, promptTokens: Int.max, contextTokens: Int.max))
    }
}
