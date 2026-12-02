// Opt-in actual mixed-backend overlap; one owned host, four real streams.
import CryptoKit
import Darwin
import Foundation
import Metal
import MLX
import MLXLMCommon
import SwiftData
import XCTest
import Tokenizers
@testable import LLMini

#if DEBUG
final class PhysicalDualModelOverlapTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    @MainActor
    func testRealMixedBackendsOverlapAndIndependentStop() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_PHYSICAL_DUAL_OVERLAP"] == "1" else {
            throw XCTSkip("Explicit isolated declared mixed-backend overlap selection required")
        }
        let source = URL(fileURLWithPath: #filePath)
        let repo = source.deletingLastPathComponent().deletingLastPathComponent()
        let sourceSHA = digest(try Data(contentsOf: source))
        let nonce = try XCTUnwrap(env["LLMINI_OVERLAP_NONCE"])
        try demand(env["LLMINI_TEST_HOST"] == "1" && env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1"
            && nonce.range(of: "^[a-f0-9]{32}$", options: .regularExpression) != nil
            && env["LLMINI_OVERLAP_SOURCE_SHA256"] == sourceSHA, "exclusive-source-bound-host-required")
        let output = URL(fileURLWithPath: try XCTUnwrap(env["LLMINI_OVERLAP_OUTPUT"])).standardizedFileURL
        let declaredPair = env["LLMINI_OVERLAP_PAIR"] ?? "ornith-muse"
        let externalPair = declaredPair == "granite8-agents-native194"
        let campaign = repo.appendingPathComponent(externalPair
            ? ".local/verification/2026-09-10/recovery194"
            : ".local/verification/2026-09-08/continuation192")
        let outputPattern = externalPair ? "^native194-overlap-[1-9][0-9]*$" : "^item11-overlap[1-9][0-9]*$"
        try demand(output == output.resolvingSymlinksInPath() && output.lastPathComponent == "harness-output"
            && output.deletingLastPathComponent().deletingLastPathComponent() == campaign
            && output.deletingLastPathComponent().lastPathComponent.range(of: outputPattern, options: .regularExpression) != nil
            && (try FileManager.default.contentsOfDirectory(atPath: output.path)).isEmpty, "fresh-owned-output-required")
        let packages: [URL], labels: [String], formats: [ModelPackageFormat]
        switch declaredPair {
        case "ornith-muse":
            packages = try ["Ornith-1.5-9B-MLX-4bit", "Muse-Glimmer-30B-GGUF"].map {
                try PhysicalTestPaths.package(named: $0, environment: env)
            }
            labels = ["Ornith", "Muse"]; formats = [.mlxSafetensors, .gguf]
        case "qwen35-small-674aaa72-8fea6208":
            packages = try ["Qwen3.5-2B-MLX-4bit-674aaa72", "Qwen3.5-0.8B-GGUF-8fea6208"].map {
                try PhysicalTestPaths.package(named: $0, environment: env)
            }
            labels = ["Qwen3.5 2B MLX", "Qwen3.5 0.8B GGUF"]; formats = [.mlxSafetensors, .gguf]
        case "granite8-agents-native194":
            let external = try PhysicalTestPaths.required("LLMINI_TEST_MODELS_ROOT", environment: env)
            packages = ["granite-4.2-8b-MLX-4bit", "Agents-A1-4B"].map { external.appendingPathComponent($0) }
            labels = ["Granite4.2 8B MLX", "Agents A1 4B MLX"]; formats = [.mlxSafetensors, .mlxSafetensors]
        default: throw Failure(code: "undeclared-pair-refused")
        }
        try demand(env[externalPair ? "LLMINI_OVERLAP_PRIMARY_PATH" : "LLMINI_OVERLAP_MLX_PATH"] == packages[0].path
            && env[externalPair ? "LLMINI_OVERLAP_SECONDARY_PATH" : "LLMINI_OVERLAP_GGUF_PATH"] == packages[1].path
            && packages.allSatisfy { $0 == $0.resolvingSymlinksInPath() }, "exact-preserved-pair-required")
        let identity = try XCTUnwrap(ComputerAppProcessIdentity.live(
            bundleIdentifier: try XCTUnwrap(Bundle.main.bundleIdentifier), processID: ProcessInfo.processInfo.processIdentifier))
        let executable = try XCTUnwrap(Bundle.main.executableURL)
        try demand(executable.resolvingSymlinksInPath().path == identity.executablePath, "exact-host-executable-required")
        executionTimeAllowance = 1_800 // The sibling runner owns the finite 1,820 s process watchdog.
        let deadline = ContinuousClock.now.advanced(by: .seconds(1_740))
        let fixture = output.appendingPathComponent("fixture-" + nonce, isDirectory: true)
        try FileManager.default.createDirectory(at: fixture, withIntermediateDirectories: false)
        let storeURL = fixture.appendingPathComponent("Chats.store")
        let trace = RealManagedTextProducerTrace()
        let recorder = OverlapPreparedRecorder(output: output)
        var store: ChatStore?, owners: DualModelRuntimeOwners?
        var threads: [ChatThread] = []
        var models: [DiscoveredModel] = []
        var fingerprints: [String] = []
        var starts: [Int] = []
        var expectedRuns: [[String]] = []
        var memoryEvidence: [[String: String]] = []
        var releaseAt: Double?
        var failure: String?
        var verified = false, joined = false
        var telemetry: OverlapMemoryTelemetry?
        var telemetryTask: Task<Void, Never>?
        do {
            let actualStore = try ChatStore(localStoreURL: storeURL); store = actualStore
            let actualOwners = try DualModelRuntimeOwners(store: actualStore,
                appSkillLibrary: AppSkillLibrary(rootURL: fixture.appendingPathComponent("skills")),
                appPersonaLibrary: AppPersonaLibrary(storageRootURL: fixture.appendingPathComponent("personas"), mutationAllowed: { false }),
                sharedMemoryStore: PersistentMemoryStore())
            owners = actualOwners
            let lanes = [actualOwners.primary, actualOwners.secondary]
            let engines = lanes.map { $0.runtime.engine }
            let meter = try OverlapMemoryTelemetry(owners: actualOwners); telemetry = meter
            meter.recordPhase("owners-ready")
            telemetryTask = Task { @MainActor in
                while !Task.isCancelled {
                    meter.sample()
                    do { try await Task.sleep(for: .milliseconds(200)) } catch { return }
                }
            }
            for index in 0..<2 {
                let thread = try actualStore.createThread(mode: .local)
                configure(thread, title: labels[index], nonce: nonce)
                if externalPair {
                    thread.temperature = 1; thread.topP = 0.95; thread.seed = 194
                }
                threads.append(thread)
                meter.recordPhase("before-package-probe-\(index)")
                let inspection = try await engines[index]._preflightPackageForTesting(at: packages[index])
                meter.recordPhase("after-package-probe-\(index)")
                try demand(inspection.isLoadable && inspection.canonicalURL == packages[index]
                    && inspection.format == formats[index], "actual-full-package-probe-required")
                if externalPair {
                    try demand(inspection.architecture == (index == 0 ? "granite" : "qwen3_5")
                        && inspection.sizeBytes == (index == 0 ? 4_945_853_970 : 9_078_620_456), "native194-exact-package-geometry-required")
                }
                let model = DiscoveredModel(inspection: inspection)
                _ = try ManagedModelMemoryPlan.precheck(model: model)
                models.append(model)
            }
            try actualStore.saveLocalChanges()
            let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(models: models))
            await library.scan()
            let routing = ChatModelRouting(owners: actualOwners, store: actualStore)
            for index in 0..<2 { try routing.select(models[index], use: .concurrentText, for: threads[index]) }
            meter.recordPhase("before-mode-admission")
            try routing.beginComparison(library: library)
            meter.recordPhase("after-mode-admission")
            routing.installControllerAdmission(library: library)
            for index in 0..<2 {
                try demand(try routing.lane(for: routing.route(for: threads[index], library: library)).id == lanes[index].id,
                    "exact-independent-lane-required")
                meter.recordPhase("before-runtime-load-\(index)")
                try await load(lanes[index].runtime, model: models[index], overall: deadline)
                meter.recordPhase("after-joined-runtime-load-\(index)")
                meter.recordPhase("before-continuity-\(index)")
                fingerprints.append(try await engines[index].revalidateLoadedModelContinuity())
                meter.recordPhase("after-continuity-\(index)")
                try routing.validateLoaded(routing.route(for: threads[index], library: library), thread: threads[index], library: library)
                try demand(engines[index]._generationStreamStartCountForTesting == 0
                    && engines[index].isManagedComparisonModel && actualOwners.admission.phase(of: lanes[index].slot) == .resident,
                    "fresh-real-accounted-residency-required")
            }
            meter.recordPhase("both-models-resident")
            let access = try actualOwners.structuredMemory.access(for: threads[0].runtimeDescriptor.identity, scope: .personal)
            let otherAccess = try actualOwners.structuredMemory.access(for: threads[1].runtimeDescriptor.identity, scope: .personal)
            try demand(access.storage == .session && otherAccess.storage == .session
                && (try actualOwners.structuredMemory.list(access)).isEmpty, "fresh-shared-session-required")
            let sentinel1 = "Overlap session preference: use label FIRST_" + nonce + "."
            let sentinel2 = "Overlap session preference: use label SECOND_" + nonce + "."
            let remembered = try actualOwners.structuredMemory.remember(sentinel1, access: access)
            try demand(remembered.contextResetError == nil && remembered.value.didChange
                && (try actualOwners.structuredMemory.list(otherAccess)) == [remembered.value.fact], "real-shared-session-commit-required")
            memoryEvidence.append(["factID": remembered.value.fact.id.uuidString, "revision": remembered.value.fact.revision.uuidString,
                "ownerRevision": actualOwners.structuredMemory.revision.uuidString, "text": sentinel1])
            for engine in engines {
                try await engine._installRealManagedProducerTraceForTesting(trace)
                try await engine._installRealCompactPreparedInputObserverForTesting { try recorder.observe($0) }
            }
            expectedRuns.append(try startPair(lanes: lanes, threads: threads, round: 1))
            try await wait(lanes: lanes, trace: trace, identity: identity, store: actualStore,
                deadline: min(deadline, ContinuousClock.now.advanced(by: .seconds(650)))) {
                lanes.allSatisfy { !$0.controller.isGenerating && !$0.runtime.runSupervisor.hasActiveRun }
            }
            let first = try pair(trace.snapshot(), round: 0)
            try overlap(first)
            try demand(first.allSatisfy { $0.joinedAt != nil }, "first-pair-native-joins-required")
            try verifyRuns(first, expected: expectedRuns[0], threads: threads, models: models, fingerprints: fingerprints)
            let firstAnswers = try durableAnswers(threads: threads, expectedStatuses: [[.completed], [.completed]])
            try demand(firstAnswers[0][0].text != firstAnswers[1][0].text, "distinct-durable-first-answers-required")
            try publish(try encoder().encode(firstAnswers), name: "first-durable-answers.json", output: output)
            try recorder.verify(round: 1, models: models, fingerprints: fingerprints, sentinel: sentinel1, absent: nil)
            let changed = try actualOwners.structuredMemory.update(remembered.value.fact, text: sentinel2, access: access)
            try demand(changed.contextResetError == nil && changed.value.didChange
                && changed.value.fact.id == remembered.value.fact.id && changed.value.fact.revision != remembered.value.fact.revision
                && (try actualOwners.structuredMemory.list(otherAccess)) == [changed.value.fact], "shared-session-update-must-invalidate-both")
            memoryEvidence.append(["factID": changed.value.fact.id.uuidString, "revision": changed.value.fact.revision.uuidString,
                "ownerRevision": actualOwners.structuredMemory.revision.uuidString, "text": sentinel2])
            expectedRuns.append(try startPair(lanes: lanes, threads: threads, round: 2))
            try await wait(lanes: lanes, trace: trace, identity: identity, store: actualStore,
                deadline: min(deadline, ContinuousClock.now.advanced(by: .seconds(480)))) {
                let rows = trace.snapshot().streams
                return rows.count == 4 && rows.suffix(2).allSatisfy { $0.nativeSamples.count >= 3 && $0.joinedAt == nil }
            }
            let second = try pair(trace.snapshot(), round: 1)
            try overlap(second)
            try verifyRuns(second, expected: expectedRuns[1], threads: threads, models: models, fingerprints: fingerprints)
            try recorder.verify(round: 2, models: models, fingerprints: fingerprints, sentinel: sentinel2, absent: sentinel1)
            let primaryID = try XCTUnwrap(lanes[0].controller.runControlID(for: threads[0]))
            try demand(primaryID.uuid.uuidString == expectedRuns[1][0]
                && lanes[0].controller.stop(thread: threads[0], expectedRunID: primaryID, using: lanes[0].runtime), "exact-primary-stop-required")
            await lanes[0].controller.stopAndWait(using: lanes[0].runtime)
            try demand(try await engines[0].revalidateLoadedModelContinuity() == fingerprints[0], "primary-package-changed")
            try await lanes[0].runtime.unload()
            releaseAt = ProcessInfo.processInfo.systemUptime
            try demand(engines[0].isModelLifecycleFullyReleased && actualOwners.admission.phase(of: .primary) == nil
                && !actualOwners.admission.mayPurgeProcessWideCache && engines[1].isModelLoaded
                && lanes[1].controller.isGenerating && lanes[1].controller.runControlID(for: threads[1])?.uuid.uuidString == expectedRuns[1][1]
                && trace.snapshot().streams.last(where: { $0.binding.lane == "secondary" })?.joinedAt == nil,
                "primary-release-must-preserve-live-secondary")
            try await wait(lanes: lanes, trace: trace, identity: identity, store: actualStore,
                deadline: min(deadline, ContinuousClock.now.advanced(by: .seconds(480)))) {
                !lanes[1].controller.isGenerating && !lanes[1].runtime.runSupervisor.hasActiveRun
            }
            let finished = try pair(trace.snapshot(), round: 1)
            try demand(finished.allSatisfy { $0.joinedAt != nil }
                && finished[0].joinedAt! <= releaseAt! && finished[1].nativeSamples.contains(where: { $0 > releaseAt! }),
                "actual-secondary-native-progress-after-primary-unload-required")
            try demand(try await engines[1].revalidateLoadedModelContinuity() == fingerprints[1], "secondary-package-changed")
            let durable = try durableAnswers(threads: threads, expectedStatuses: [[.completed, .cancelled], [.completed, .completed]])
            try publish(try encoder().encode(durable), name: "durable-answers.json", output: output)
            try demand(durable[1][1].text != durable[0][0].text && durable[1][1].text != durable[1][0].text,
                "independent-nonempty-secondary-answer-required")
            starts = engines.map { $0._generationStreamStartCountForTesting }
            try demand(starts == [2, 2] && recorder.snapshot().count == 4, "exact-four-real-streams-required")
            verified = true
        } catch {
            let failedPhase = telemetry?.phaseEvents.last?.phase ?? "setup"
            telemetry?.recordPhase("failed-after:" + failedPhase)
            failure = String(describing: error)
        }

        telemetry?.recordPhase("before-cleanup")
        // Every exit signals both supervisors before awaiting either join.
        if let owners {
            _ = owners.primary.runtime.runSupervisor.requestCancellation()
            _ = owners.secondary.runtime.runSupervisor.requestCancellation()
            starts = [owners.primary.runtime.engine._generationStreamStartCountForTesting,
                      owners.secondary.runtime.engine._generationStreamStartCountForTesting]
            do { try await owners.shutdown() } catch { failure = failure ?? "cleanup: \(error)" }
            joined = owners.hasShutDown && owners.primary.runtime.engine.isModelLifecycleFullyReleased
                && owners.secondary.runtime.engine.isModelLifecycleFullyReleased
                && !owners.primary.controller.isGenerating && !owners.secondary.controller.isGenerating
                && owners.primary.controller.pendingApproval == nil && owners.secondary.controller.pendingApproval == nil
                && owners.admission.reservedBytes == 0 && owners.admission.mayPurgeProcessWideCache
            if !joined { failure = failure ?? "native-models-or-supervisors-not-joined" }
        }
        telemetry?.recordPhase("after-cleanup")
        telemetry?.sample()
        telemetryTask?.cancel(); await telemetryTask?.value
        if telemetry?.failure != nil { failure = failure ?? telemetry?.failure }
        if joined || owners == nil {
            do { try store?.shutdown() } catch { failure = failure ?? "store-cleanup: \(error)" }
        }
        let finalTrace = trace.snapshot()
        if let traceFailure = finalTrace.failure { failure = failure ?? "trace: " + traceFailure }
        try publish(try encoder().encode(finalTrace), name: "native-producer-trace.json", output: output)
        let timing: [[String: Any]] = finalTrace.streams.map { stream in
            let first = stream.nativeSamples.first, last = stream.nativeSamples.last
            let seconds = first.flatMap { first in last.map { $0 - first } }
            return ["lane": stream.binding.lane, "runID": stream.binding.runID.uuidString,
                "nativeSampleCount": stream.nativeSamples.count,
                "nativeStartToFirstTokenSeconds": first.map { $0 - stream.beganAt } as Any? ?? NSNull(),
                "nativeDecodeSpanSeconds": seconds as Any? ?? NSNull(),
                "nativeDecodeTokensPerSecond": seconds.flatMap { $0 > 0 ? Double(max(0, stream.nativeSamples.count - 1)) / $0 : nil } as Any? ?? NSNull()]
        }
        try publish(try JSONSerialization.data(withJSONObject: timing, options: [.sortedKeys]), name: "native-timing-summary.json", output: output)
        try publish(try encoder().encode(telemetry?.samples ?? []), name: "memory-samples.json", output: output)
        try publish(try encoder().encode(telemetry?.phaseEvents ?? []), name: "load-phase-events.json", output: output)
        try publish(try JSONSerialization.data(withJSONObject: memoryEvidence, options: [.sortedKeys]), name: "memory-revisions.json", output: output)
        let recordIndex = try recorder.index()
        try publish(try JSONSerialization.data(withJSONObject: recordIndex, options: [.sortedKeys]), name: "actual-prepared-inputs.json", output: output)
        let result: [String: Any] = ["status": failure == nil && verified && joined ? "passed" : "failed",
            "kind": "managed-native-overlap-v1", "failure": failure ?? "", "fixtureNonce": nonce,
            "hostPID": identity.processID, "hostProcessIdentity": ["pid": identity.processID,
                "startSeconds": identity.startSeconds, "startMicroseconds": identity.startMicroseconds,
                "executablePath": identity.executablePath], "hostExecutableSHA256": digest(try Data(contentsOf: executable)),
            "sourceSHA256": sourceSHA, "packagePaths": packages.map(\.path), "packageFingerprints": fingerprints,
            "actualGenerationStreamStarts": starts, "expectedRunIDs": expectedRuns,
            "primaryReleasedAt": releaseAt as Any? ?? NSNull(), "cleanupJoined": joined,
            "nativeUIAcceptanceClaimed": false, "wholeItem11AcceptanceClaimed": false]
        try publish(try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys]), name: "result.json", output: output)
        XCTAssertNil(failure, failure ?? "")
        XCTAssertTrue(verified && joined)
    }

    @MainActor
    func testNative194ExternalCatalogMetadata() async throws {
        let context = try native194Context(caseID: "catalog")
        executionTimeAllowance = 300
        let deadline = ContinuousClock.now.advanced(by: .seconds(240))
        let names = ["Agents-A1-4B", "gemma-4-12B-agentic-fable5-composer2.5-v2-3.5x-tau2-GGUF",
            "gemma-4-12B-it-MLX-4bit", "gemma-4-12B-it-QAT-GGUF", "gemma-4-31b-it-UD-MLX-4bit",
            "gemma-4-E4B-Agentic-Opus-Reasoning-GeminiCLI-mlx-4bit", "granite-4.2-30b-MLX-4bit",
            "granite-4.2-8b-MLX-4bit", "K2-Horizon-MoVA-36B-A4B-MLX-4bit", "Muse-Glimmer-30B-GGUF",
            "Nex-N2.5-mini-MLX-4bit", "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit",
            "Ornith-1.5-35B-A3B-MLX-4bit", "Ornith-1.5-9B-MLX-4bit", "Qwen3.8-27B-4bit"]
        let modelsRoot = try PhysicalTestPaths.required("LLMINI_TEST_MODELS_ROOT", environment: ProcessInfo.processInfo.environment)
        var rows: [[String: Any]] = [], failures: [String] = []
        for name in names {
            do {
                try demand(ContinuousClock.now < deadline, "catalog-deadline")
                let package = modelsRoot.appendingPathComponent(name)
                try demand(package == package.resolvingSymlinksInPath(), "exact-external-package-required")
                let inspection = try await ModelPackageProbe.probe(at: package)
                let reasons = inspection.incompatibilities.map { $0.localizedDescription }
                rows.append(["package": package.path, "format": inspection.format.rawValue,
                    "architecture": inspection.architecture as Any? ?? NSNull(), "sizeBytes": inspection.sizeBytes,
                    "isLoadable": inspection.isLoadable, "incompatibilities": reasons,
                    "directEntryCount": inspection.directEntryCount])
                if name.hasPrefix("granite-4.2-") {
                    try demand(inspection.isLoadable && inspection.architecture == "granite", "granite-package-rejected:" + name)
                    let raw = try BoundedFileReader.read(at: package.appendingPathComponent("chat_template.jinja"), maximumBytes: 64 * 1024)
                    try demand(!raw.isTruncated && MLXToolCallFormatPolicy.declaration(in: String(data: raw.data, encoding: .utf8)) == .xmlFunction,
                        "actual-granite-XML-template-required")
                } else if name.hasPrefix("K2-") {
                    try demand(!inspection.isLoadable && inspection.sizeBytes == 21_072_747_354,
                        "K2-size-and-refusal-required")
                    try demand(inspection.incompatibilities.contains { if case .unsupportedArchitecture("k2_horizon_mova") = $0 { return true }; return false },
                        "K2-native-architecture-refusal-required")
                    try demand(!inspection.incompatibilities.contains { if case .invalidSafetensorsMetadata = $0 { return true }; return false },
                        "K2-null-metadata-still-rejected")
                } else if name.hasPrefix("gemma-4-E4B-") {
                    try demand(!inspection.isLoadable && inspection.sizeBytes == 0, "incomplete-E4B-changed-recheck-catalog")
                } else if name == "Nex-N2.5-mini-MLX-4bit" {
                    try demand(inspection.isLoadable && inspection.architecture == "qwen3_5_moe",
                        "Nex-native-preflight-rejected")
                }
            } catch { failures.append(name + ": " + String(describing: error)) }
        }
        let result: [String: Any] = ["status": failures.isEmpty ? "passed" : "failed", "failures": failures,
            "kind": "metadata-only-native194", "rows": rows, "sourceSHA256": context.sourceSHA,
            "nonce": context.nonce, "hostPID": context.identity.processID,
            "modelLoadAttempts": 0, "inferenceAttempts": 0, "productionStoreOpened": false]
        try publish(try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys]), name: "result.json", output: context.output)
        XCTAssertEqual(rows.count, 15)
        XCTAssertTrue(failures.isEmpty, failures.joined(separator: "\n"))
    }

    @MainActor func testNative194Granite8XMLToolResultNextTurnAndStop() async throws {
        try await native194Single(caseID: "granite8", name: "granite-4.2-8b-MLX-4bit", architecture: "granite", expectedBytes: 4_945_853_970)
    }
    @MainActor func testNative194Granite30XMLToolResultNextTurnAndStop() async throws {
        try await native194Single(caseID: "granite30", name: "granite-4.2-30b-MLX-4bit", architecture: "granite", expectedBytes: 16_469_111_945)
    }
    @MainActor func testNative194NexXMLToolResultNextTurnAndStop() async throws {
        try await native194Single(caseID: "nex", name: "Nex-N2.5-mini-MLX-4bit", architecture: "qwen3_5_moe", expectedBytes: 19_509_024_201)
    }

    private struct Native194Context {
        let output: URL, nonce: String, sourceSHA: String
        let identity: ComputerAppProcessIdentity
    }
    @MainActor private func native194Context(caseID: String) throws -> Native194Context {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_NATIVE194"] == "1", env["LLMINI_NATIVE194_CASE"] == caseID else {
            throw XCTSkip("Explicit isolated native194 \(caseID) selection required")
        }
        let source = URL(fileURLWithPath: #filePath), sourceSHA = digest(try Data(contentsOf: URL(fileURLWithPath: #filePath)))
        let repo = source.deletingLastPathComponent().deletingLastPathComponent()
        let nonce = try XCTUnwrap(env["LLMINI_NATIVE194_NONCE"])
        try demand(env["LLMINI_TEST_HOST"] == "1" && env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1"
            && env["LLMINI_NATIVE194_SOURCE_SHA256"] == sourceSHA
            && nonce.range(of: "^[a-f0-9]{32}$", options: .regularExpression) != nil, "exclusive-current-source-nonce-required")
        let output = URL(fileURLWithPath: try XCTUnwrap(env["LLMINI_NATIVE194_OUTPUT"])).standardizedFileURL
        let campaign = repo.appendingPathComponent(".local/verification/2026-09-10/recovery194")
        try demand(output == output.resolvingSymlinksInPath() && output.lastPathComponent == "harness-output"
            && output.deletingLastPathComponent().deletingLastPathComponent() == campaign
            && output.deletingLastPathComponent().lastPathComponent.range(of: "^native194-" + caseID + "-[1-9][0-9]*$", options: .regularExpression) != nil
            && (try FileManager.default.contentsOfDirectory(atPath: output.path)).isEmpty, "fresh-owned-native194-output-required")
        let identity = try XCTUnwrap(ComputerAppProcessIdentity.live(bundleIdentifier: try XCTUnwrap(Bundle.main.bundleIdentifier),
            processID: ProcessInfo.processInfo.processIdentifier))
        try demand(Bundle.main.executableURL?.resolvingSymlinksInPath().path == identity.executablePath, "exact-live-native194-host-required")
        return .init(output: output, nonce: nonce, sourceSHA: sourceSHA, identity: identity)
    }

    @MainActor private func native194Single(caseID: String, name: String, architecture: String, expectedBytes: Int64) async throws {
        let context = try native194Context(caseID: caseID)
        executionTimeAllowance = 1_200 // Root owns the separate finite isolated-process watchdog.
        let deadline = ContinuousClock.now.advanced(by: .seconds(1_140))
        let package = try PhysicalTestPaths.package(named: name, environment: ProcessInfo.processInfo.environment)
        try demand(ProcessInfo.processInfo.environment["LLMINI_NATIVE194_PACKAGE"] == package.path
            && package == package.resolvingSymlinksInPath(), "exact-native194-single-package-required")
        let fixture = context.output.appendingPathComponent("fixture-" + context.nonce)
        try FileManager.default.createDirectory(at: fixture, withIntermediateDirectories: false)
        let folder = fixture.appendingPathComponent("workspace")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        // The random file token is absent from the user request/system; successful
        // final output must obtain it through the actual read_file result.
        let fileToken = "FILE_" + UUID().uuidString.replacingOccurrences(of: "-", with: "")
        let fixtureBytes = Data((fileToken + "\nLiteral: <tag> & \"quotes\" / café / \\n\n").utf8)
        _ = try WorkspacePathPolicy(rootURL: folder).createFileExclusively(at: "input.txt", data: fixtureBytes)
        var store: ChatStore?, owners: DualModelRuntimeOwners?, meter: OverlapMemoryTelemetry?
        var telemetryTask: Task<Void, Never>?
        let tape = Native194TokenTape()
        var failure: String?, fingerprint: String?, selectedFormat: String?
        var verified = false, joined = false, loadSeconds: Double?
        var runRows: [[String: Any]] = [], passRows: [[String: Any]] = []
        var passCount = 0
        do {
            let actualStore = try ChatStore(localStoreURL: fixture.appendingPathComponent("Chats.store")); store = actualStore
            let actualOwners = try DualModelRuntimeOwners(store: actualStore,
                appSkillLibrary: AppSkillLibrary(rootURL: fixture.appendingPathComponent("skills")),
                appPersonaLibrary: AppPersonaLibrary(storageRootURL: fixture.appendingPathComponent("personas"), mutationAllowed: { false }),
                sharedMemoryStore: PersistentMemoryStore()); owners = actualOwners
            let lane = actualOwners.primary, engine = lane.runtime.engine
            let telemetry = try OverlapMemoryTelemetry(owners: actualOwners); meter = telemetry
            telemetry.recordPhase("before-package-probe")
            telemetryTask = Task { @MainActor in
                while !Task.isCancelled {
                    telemetry.sample()
                    do { try await Task.sleep(for: .milliseconds(200)) } catch { return }
                }
            }
            let inspection = try await engine._preflightPackageForTesting(at: package)
            try demand(inspection.canonicalURL == package && inspection.isLoadable && inspection.format == .mlxSafetensors
                && inspection.architecture == architecture && inspection.sizeBytes == expectedBytes, "full-native-package-preflight-required")
            // Exclusive inference has its own legacy policy. This additional
            // opt-in harness gate keeps a large first probe off a pressured host.
            let physical = ProcessInfo.processInfo.physicalMemory
            let used = try XCTUnwrap(SystemMemoryMetrics.usedPhysicalBytes())
            let required = UInt64(expectedBytes) + 8 * ManagedModelMemoryPlan.gib
            try demand(physical > required && used < physical - required, "fresh-single-probe-headroom-required")
            let model = DiscoveredModel(inspection: inspection)
            let thread = try actualStore.createThread(mode: .local)
            try actualStore.updateChatSettings(thread, operation: "prepare native194 single") {
                configure($0, title: name, nonce: context.nonce)
                $0.agentMode = true; $0.projectPath = folder.path; $0.workspaceAccessMode = .trustReads
                $0.userMemoryEnabled = false; $0.projectContextEnabled = false
                $0.temperature = 1; $0.topP = 0.95; $0.seed = 194; $0.maxTokens = 256
                $0.systemPrompt = "Use tools only when the user requests a file read. Read only input.txt using a relative path. Return a short final answer after the successful tool result."
            }
            let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(models: [model]))
            await library.scan()
            let routing = ChatModelRouting(owners: actualOwners, store: actualStore)
            try routing.select(model, use: .single, for: thread)
            routing.installControllerAdmission(library: library)
            telemetry.recordPhase("before-native-load")
            let loadStart = ProcessInfo.processInfo.systemUptime
            try await load(lane.runtime, model: model, overall: deadline)
            loadSeconds = ProcessInfo.processInfo.systemUptime - loadStart
            telemetry.recordPhase("after-joined-native-load")
            fingerprint = try await engine.revalidateLoadedModelContinuity()
            let parser = try await engine._installTokenizerObserverForTesting { tape.observe($0) }
            selectedFormat = parser.format
            try demand(parser.format == "xml_function", "actual-native-XML-parser-required")
            try engine._installRealMLXAgentPassObserverForTesting { system, messages, tools, media in
                passCount += 1
                // Stop before a seventh model pass. This observer neither
                // alters the prompt/schema nor fabricates a model event.
                try self.demand(passCount <= 6 && media == nil, "native194-bounded-real-pass-limit")
                let schema = try GGUFToolProtocol.promptMetadata(for: tools)
                let messageBytes = messages.reduce(0) { $0 + $1.content.utf8.count }
                try self.demand(system.utf8.count + messageBytes + schema.schemaJSON.utf8.count <= 32 * 1024,
                    "native194-small-logical-prompt-bound")
                if let previous = engine.lastQwenPassMetrics {
                    passRows.append(self.native194Metrics(previous))
                    try self.demand(previous.logicalPromptTokens <= 8_192, "native194-actual-prompt-token-bound")
                }
            }
            telemetry.recordPhase("before-real-tool-run")
            let started = ProcessInfo.processInfo.systemUptime
            try demand(lane.controller.send(prompt: "Read input.txt with read_file. Return only the first line exactly. Do not edit files or run commands.",
                images: [], videos: [], docs: [], thread: thread, runtime: lane.runtime), "tool-send-refused")
            try await native194Wait(lane: lane, store: actualStore, identity: context.identity, deadline: deadline) {
                !lane.controller.isGenerating && !lane.runtime.runSupervisor.hasActiveRun
            }
            let record = try XCTUnwrap(thread.runRecords.max { $0.createdAt < $1.createdAt })
            let state = try XCTUnwrap(record.runtimeState)
            let read = try XCTUnwrap(state.canonicalToolExchanges.first { $0.call.name == "read_file" && $0.result?.succeeded == true })
            try demand(read.call.arguments["path"]?.asString() == "input.txt"
                && read.result?.content.contains(fileToken) == true && state.mutationReceipts.isEmpty,
                "real-relative-read-result-required")
            try demand(record.status == .completed && state.finalAnswer?.contains(fileToken) == true,
                "tool-run-failed-or-unverified-completion")
            let replay = MLXRawXMLReconstruction.replay(tape.raw.snapshot())
            try demand(replay.isComplete && replay.passes.contains { $0.text.contains("<function=read_file>") },
                "actual-raw-XML-read-evidence-required")
            if let metrics = engine.lastQwenPassMetrics { passRows.append(native194Metrics(metrics)) }
            runRows.append(["case": "actualXMLToolResult", "runID": record.id.uuidString,
                "elapsedSeconds": ProcessInfo.processInfo.systemUptime - started,
                "status": record.status.rawValue, "finalAnswer": state.finalAnswer ?? "",
                "callID": read.call.id.uuidString, "path": read.call.arguments["path"]?.asString() ?? "",
                "observation": read.result?.content ?? ""])
            // Re-open already-saved results; no save repairs a false success.
            let fresh = ModelContext(try XCTUnwrap(thread.modelContext).container)
            let saved = try XCTUnwrap(try fresh.fetch(FetchDescriptor<AgentRunRecord>()).first { $0.id == record.id })
            try demand(saved.status == .completed && saved.runtimeState?.finalAnswer == state.finalAnswer, "durable-tool-completion-required")
            let rawAfterTool = tape.raw.snapshot()
            try publish(try encoder().encode(rawAfterTool), name: "tool-raw-decoder.json", output: context.output)
            try publish(try encoder().encode(state.canonicalToolExchanges), name: "durable-tool-exchanges.json", output: context.output)
            try demand(try Data(contentsOf: folder.appendingPathComponent("input.txt")) == fixtureBytes
                && (try FileManager.default.contentsOfDirectory(atPath: folder.path)).sorted() == ["input.txt"], "fixture-mutated")
            try actualStore.updateChatSettings(thread, operation: "prepare native194 ordinary followup") {
                $0.agentMode = false; $0.projectPath = nil; $0.projectContextEnabled = false
                $0.systemPrompt = "Follow the user's requested answer format exactly."
            }
            let next = "NEXT_" + context.nonce
            try await native194Ordinary(label: "next-turn", prompt: "Reply with exactly " + next, expected: next,
                thread: thread, lane: lane, store: actualStore, context: context, deadline: deadline, rows: &runRows)
            try actualStore.updateChatSettings(thread, operation: "prepare native194 stop") { $0.maxTokens = 1_024 }
            let oldIDs = Set(thread.runRecords.map(\.id)), before = tape.decodeCount
            try demand(lane.controller.send(prompt: "Write a detailed guide to growing herbs with at least twenty numbered paragraphs and concrete examples.",
                images: [], videos: [], docs: [], thread: thread, runtime: lane.runtime), "stop-send-refused")
            try await native194Wait(lane: lane, store: actualStore, identity: context.identity, deadline: deadline) {
                tape.decodeCount >= before + 8 || !lane.controller.isGenerating
            }
            try demand(lane.controller.isGenerating && lane.controller.stop(using: lane.runtime), "active-real-decode-stop-required")
            await lane.controller.stopAndWait(using: lane.runtime)
            let cancelled = try XCTUnwrap(thread.runRecords.first { !oldIDs.contains($0.id) })
            try demand(cancelled.status == .cancelled && !lane.controller.isGenerating && !lane.runtime.runSupervisor.hasActiveRun,
                "stop-must-join-and-save-cancelled")
            runRows.append(["case": "stop", "status": cancelled.status.rawValue, "runID": cancelled.id.uuidString])
            try actualStore.updateChatSettings(thread, operation: "prepare native194 after-stop") { $0.maxTokens = 256 }
            let after = "AFTER_" + context.nonce
            try await native194Ordinary(label: "after-stop", prompt: "Reply with exactly " + after, expected: after,
                thread: thread, lane: lane, store: actualStore, context: context, deadline: deadline, rows: &runRows)
            try demand(try await engine.revalidateLoadedModelContinuity() == fingerprint, "package-changed-during-single")
            verified = true
        } catch { failure = String(describing: error) }
        meter?.recordPhase("before-native194-cleanup")
        if let owners {
            _ = owners.primary.runtime.runSupervisor.requestCancellation()
            _ = owners.secondary.runtime.runSupervisor.requestCancellation()
            do { try await owners.shutdown() } catch { failure = failure ?? "cleanup: \(error)" }
            joined = owners.hasShutDown && owners.primary.runtime.engine.isModelLifecycleFullyReleased
                && owners.secondary.runtime.engine.isModelLifecycleFullyReleased
                && !owners.primary.runtime.runSupervisor.hasActiveRun && !owners.secondary.runtime.runSupervisor.hasActiveRun
                && owners.admission.reservedBytes == 0
        }
        meter?.recordPhase("after-native194-cleanup")
        telemetryTask?.cancel(); await telemetryTask?.value
        if joined || owners == nil { do { try store?.shutdown() } catch { failure = failure ?? "store-cleanup: \(error)" } }
        failure = failure ?? meter?.failure
        let result: [String: Any] = ["status": failure == nil && verified && joined ? "passed" : "failed",
            "failure": failure ?? "", "case": caseID, "package": package.path, "fingerprint": fingerprint ?? "",
            "sourceSHA256": context.sourceSHA, "nonce": context.nonce, "hostPID": context.identity.processID,
            "hostExecutableSHA256": digest(try Data(contentsOf: XCTUnwrap(Bundle.main.executableURL))),
            "loadSeconds": loadSeconds as Any? ?? NSNull(), "actualParser": selectedFormat ?? "",
            "passes": passRows, "runs": runRows, "cleanupJoined": joined, "nativeUIAcceptanceClaimed": false]
        try publish(try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys]), name: "result.json", output: context.output)
        try publish(try encoder().encode(tape.snapshot()), name: "decoder-timing-events.json", output: context.output)
        try publish(try encoder().encode(meter?.samples ?? []), name: "memory-samples.json", output: context.output)
        try publish(try encoder().encode(meter?.phaseEvents ?? []), name: "load-phase-events.json", output: context.output)
        XCTAssertNil(failure, failure ?? "")
        XCTAssertTrue(verified && joined)
    }

    @MainActor private func native194Wait(lane: DualModelRuntimeOwners.Lane, store: ChatStore,
        identity: ComputerAppProcessIdentity, deadline: ContinuousClock.Instant, until predicate: () -> Bool) async throws {
        while true {
            try demand(ContinuousClock.now < deadline && lane.controller.pendingApproval == nil
                && lane.controller.agentPersistenceWarning == nil && store.persistenceError == nil
                && ComputerAppProcessIdentity.live(bundleIdentifier: identity.bundleIdentifier, processID: identity.processID) == identity,
                "native194-deadline-approval-persistence-or-host-refusal")
            if predicate() { return }
            try await Task.sleep(for: .milliseconds(50))
        }
    }
    @MainActor private func native194Ordinary(label: String, prompt: String, expected: String,
        thread: ChatThread, lane: DualModelRuntimeOwners.Lane, store: ChatStore, context: Native194Context,
        deadline: ContinuousClock.Instant, rows: inout [[String: Any]]) async throws {
        let oldIDs = Set(thread.runRecords.map(\.id)), before = Set(thread.messages.map(\.persistentModelID))
        let started = ProcessInfo.processInfo.systemUptime
        try demand(lane.controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: lane.runtime), "ordinary-send-refused")
        try await native194Wait(lane: lane, store: store, identity: context.identity, deadline: deadline) {
            !lane.controller.isGenerating && !lane.runtime.runSupervisor.hasActiveRun
        }
        let records = thread.runRecords.filter { !oldIDs.contains($0.id) }
        let messages = thread.sortedMessages.filter { !before.contains($0.persistentModelID) }
        let answer = try XCTUnwrap(messages.last { $0.role == "assistant" })
        try demand(records.count == 1 && records[0].status == .completed && records[0].kind == "chat"
            && messages.allSatisfy { $0.role != "tool" } && answer.content.contains(expected),
            "ordinary-followup-failed")
        rows.append(["case": label, "runID": records[0].id.uuidString, "status": records[0].status.rawValue,
            "answer": answer.content, "elapsedSeconds": ProcessInfo.processInfo.systemUptime - started,
            "tokensPerSecond": answer.tokensPerSecond, "generationSeconds": answer.generationDurationSeconds as Any? ?? NSNull()])
    }
    private func native194Metrics(_ metrics: QwenPassMetrics) -> [String: Any] {
        ["logicalPromptTokens": metrics.logicalPromptTokens, "newlyEvaluatedTokens": metrics.newlyEvaluatedTokens,
         "reusedPrefixTokens": metrics.reusedPrefixTokens, "generatedTokens": metrics.generatedTokens as Any? ?? NSNull(),
         "prefillSeconds": metrics.prefillSeconds as Any? ?? NSNull(), "decodeSeconds": metrics.decodeSeconds as Any? ?? NSNull(),
         "toolCallCount": metrics.toolCallCount]
    }
    private final class Native194TokenTape: @unchecked Sendable {
        struct Event: Codable { let kind: String, uptime: Double, tokenCount: Int }
        let raw = MLXRawXMLRecorder()
        private let lock = NSLock()
        private var events: [Event] = []
        var decodeCount: Int { lock.lock(); defer { lock.unlock() }; return events.filter { $0.kind == "decode" || $0.kind == "incrementalDecode" }.count }
        func observe(_ observation: MLXTokenizerObservation) {
            raw.observe(observation)
            let event: Event
            switch observation {
            case .eosTokenRead: event = .init(kind: "nativeStopSetup", uptime: ProcessInfo.processInfo.systemUptime, tokenCount: 0)
            case .decoded(let ids, _, _): event = .init(kind: "decode", uptime: ProcessInfo.processInfo.systemUptime, tokenCount: ids.count)
            case .incrementalDecoded(let token, _, _): event = .init(kind: token == nil ? "incrementalFinish" : "incrementalDecode", uptime: ProcessInfo.processInfo.systemUptime, tokenCount: token == nil ? 0 : 1)
            }
            lock.lock(); defer { lock.unlock() }
            if events.count < 8_192 { events.append(event) }
        }
        func snapshot() -> [Event] { lock.lock(); defer { lock.unlock() }; return events }
    }

    @MainActor
    func testOwnedTokenizerConstructionMemoryPhases() throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_PHYSICAL_TOKENIZER_MEMORY"] == "1" else {
            throw XCTSkip("Explicit isolated tokenizer-only memory measurement required")
        }
        let source = URL(fileURLWithPath: #filePath)
        let repo = source.deletingLastPathComponent().deletingLastPathComponent()
        let sourceSHA = digest(try Data(contentsOf: source))
        let nonce = try XCTUnwrap(env["LLMINI_TOKENIZER_NONCE"])
        try demand(env["LLMINI_TEST_HOST"] == "1" && env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1"
            && nonce.range(of: "^[a-f0-9]{32}$", options: .regularExpression) != nil
            && env["LLMINI_TOKENIZER_SOURCE_SHA256"] == sourceSHA, "exclusive-tokenizer-source-bound-host-required")
        let output = URL(fileURLWithPath: try XCTUnwrap(env["LLMINI_TOKENIZER_OUTPUT"])).standardizedFileURL
        let campaign = repo.appendingPathComponent(".local/verification/2026-09-08/continuation192")
        try demand(output == output.resolvingSymlinksInPath() && output.lastPathComponent == "harness-output"
            && output.deletingLastPathComponent().deletingLastPathComponent() == campaign
            && output.deletingLastPathComponent().lastPathComponent.range(of: "^item11-tokenizer[1-9][0-9]*$", options: .regularExpression) != nil
            && (try FileManager.default.contentsOfDirectory(atPath: output.path)).isEmpty, "fresh-owned-tokenizer-output-required")
        let package = try PhysicalTestPaths.package(named: "Qwen3.5-2B-MLX-4bit-674aaa72", environment: env)
        try demand(package == package.resolvingSymlinksInPath()
            && env["LLMINI_TOKENIZER_PATH"] == package.path, "exact-tokenizer-package-required")
        let mode = env["LLMINI_TOKENIZER_SCOPE"] ?? "plain"
        try demand(["plain", "explicit-pool"].contains(mode), "undeclared-tokenizer-scope")
        let identity = try XCTUnwrap(ComputerAppProcessIdentity.live(
            bundleIdentifier: try XCTUnwrap(Bundle.main.bundleIdentifier), processID: ProcessInfo.processInfo.processIdentifier))
        try demand(Bundle.main.executableURL?.resolvingSymlinksInPath().path == identity.executablePath,
            "exact-tokenizer-host-required")
        executionTimeAllowance = 180 // Root's finite sibling launcher must independently own/join the host.
        let deadline = ContinuousClock.now.advanced(by: .seconds(150))
        let meter = try TokenizerOnlyMemoryTelemetry()
        var failure: String?, count: Int?
        var synchronousWorkReturned = false
        do {
            try meter.record("before-construction")
            // Exactly one construction. A pool comparison is a separately declared row,
            // not an implicit second load or a production ownership change.
            if mode == "explicit-pool" {
                count = try autoreleasepool { try constructMeasuredTokenizer(package, meter: meter) }
            } else {
                count = try constructMeasuredTokenizer(package, meter: meter)
            }
            synchronousWorkReturned = true
            try meter.record("after-construction-scope-return")
            try demand(ContinuousClock.now < deadline, "bounded-tokenizer-work-deadline")
            try demand(ComputerAppProcessIdentity.live(bundleIdentifier: identity.bundleIdentifier,
                processID: identity.processID) == identity, "tokenizer-host-identity-changed")
        } catch {
            synchronousWorkReturned = true // No child task/native producer is created by this synchronous probe.
            let phase = meter.samples.last?.phase ?? "setup"
            try? meter.record("failed-after:" + phase)
            failure = String(describing: error)
        }
        let rows = try JSONSerialization.jsonObject(with: encoder().encode(meter.samples))
        let record: [String: Any] = ["schemaVersion": 1, "status": failure == nil ? "measured" : "failed",
            "kind": "owned-tokenizer-construction-memory-v1", "failure": failure ?? "", "fixtureNonce": nonce,
            "sourceSHA256": sourceSHA, "hostPID": identity.processID,
            "hostProcessIdentity": ["pid": identity.processID, "startSeconds": identity.startSeconds,
                "startMicroseconds": identity.startMicroseconds, "executablePath": identity.executablePath],
            "packagePath": package.path, "scopeMode": mode, "samples": rows,
            "encodedTokenCount": count as Any? ?? NSNull(), "synchronousWorkReturned": synchronousWorkReturned,
            "modelContainerCreated": false, "modelInferenceClaimed": false, "overlapAcceptanceClaimed": false]
        try publish(try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys]),
            name: "tokenizer-memory.json", output: output)
        XCTAssertNil(failure, failure ?? "")
    }

    @MainActor private func constructMeasuredTokenizer(_ package: URL, meter: TokenizerOnlyMemoryTelemetry) throws -> Int {
        // The same public Config and strict AutoTokenizer calls as LocalTokenizerLoader,
        // copied into this test solely because production's read helpers are private.
        // No decoder reordering, alternate token representation, or template rewrite.
        let tokenizerData = try measuredTokenizerConfiguration(package.appendingPathComponent("tokenizer.json"),
            maximumBytes: ModelPackageProbe.maximumRuntimeJSONBytes, expectedBytes: 19_989_343,
            expectedSHA: "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4", meter: meter)
        let tokenizerConfiguration = try measuredTokenizerConfiguration(package.appendingPathComponent("tokenizer_config.json"),
            maximumBytes: ModelPackageProbe.maximumRuntimeConfigurationBytes, expectedBytes: 1_139,
            expectedSHA: "e98f1901ac6f0adff67b1d540bfa0c36ac1a0cf59eb72ed78146ef89aafa1182", meter: meter)
        guard var configurationDictionary = tokenizerConfiguration.dictionary() else {
            throw Tokenizers.TokenizerError.missingConfig
        }
        let templateURL = package.appendingPathComponent("chat_template.jinja")
        try demand(templateURL == templateURL.resolvingSymlinksInPath(), "tokenizer-template-symlink")
        let template = try BoundedFileReader.read(at: templateURL, maximumBytes: ModelPackageProbe.maximumOptionalTemplateBytes)
        try demand(!template.isTruncated && template.data.count == 7_755
            && digest(template.data) == "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
            "declared-tokenizer-template-bytes-changed")
        let templateText = try XCTUnwrap(String(data: template.data, encoding: .utf8))
        configurationDictionary["chat_template"] = .init(templateText)
        let configuration = Tokenizers.Config(configurationDictionary)
        try meter.record("all-config-and-template-loaded")
        let tokenizer = try Tokenizers.AutoTokenizer.from(tokenizerConfig: configuration,
            tokenizerData: tokenizerData, strict: true)
        try meter.record("auto-tokenizer-constructed")
        let encoded = tokenizer.encode(text: "Owned tokenizer memory measurement.", addSpecialTokens: false)
        try demand(!encoded.isEmpty && encoded.count <= 128, "bounded-real-tokenizer-use-required")
        try withExtendedLifetime(tokenizer) { try meter.record("tokenizer-live-after-encode") }
        return encoded.count // No tokenizer, Config, Data, or container escapes this synchronous scope.
    }

    @MainActor private func measuredTokenizerConfiguration(_ url: URL, maximumBytes: Int,
        expectedBytes: Int, expectedSHA: String, meter: TokenizerOnlyMemoryTelemetry) throws -> Tokenizers.Config {
        try demand(url == url.resolvingSymlinksInPath(), "tokenizer-json-symlink")
        let snapshot = try BoundedFileReader.read(at: url, maximumBytes: maximumBytes)
        try demand(!snapshot.isTruncated && snapshot.data.count == expectedBytes
            && digest(snapshot.data) == expectedSHA, "declared-tokenizer-json-bytes-changed")
        try meter.record("read:" + url.lastPathComponent)
        let value = try JSONDecoder().decode(Tokenizers.Config.self, from: snapshot.data)
        try meter.record("decoded:" + url.lastPathComponent)
        return value
    }

    @MainActor private func configure(_ thread: ChatThread, title: String, nonce: String) {
        thread.title = "Owned overlap \(title) \(nonce)"
        thread.projectPath = nil; thread.projectBookmarkData = nil; thread.projectContextEnabled = false
        thread.agentMode = false; thread.councilEnabled = false; thread.agentInstructionsEnabled = false
        thread.projectMemoryEnabled = false; thread.userMemoryEnabled = true
        thread.automaticCompactionEnabled = false; thread.automaticLongTaskContinuation = false
        thread.kvCacheMode = .off; thread.temperature = 0; thread.topP = 1; thread.topK = 0; thread.minP = 0
        thread.seed = 192; thread.maxTokens = 1024; thread.thinkingEnabled = false; thread.reasoningStrength = .none
        thread.repetitionPenalty = 1; thread.presencePenalty = 0; thread.frequencyPenalty = 0
        thread.historyLimit = ChatGenerationDefaults.historyLimit
        thread.contextTokens = 0; thread.activeCompactionSummary = nil; thread.compactedThroughTimestamp = nil
        thread.systemPrompt = "Answer the user's text request directly. No tools are available."
    }

    @MainActor private func startPair(lanes: [DualModelRuntimeOwners.Lane], threads: [ChatThread], round: Int) throws -> [String] {
        let prompts = round == 1
            ? ["Write a detailed practical guide to maintaining a small balcony herb garden, in numbered paragraphs. Continue with concrete seasonal examples until your answer is complete.",
               "Write a detailed practical guide to organizing a home astronomy journal, in numbered paragraphs. Continue with concrete seasonal examples until your answer is complete."]
            : ["Write a long, detailed guide to building a weekly reading routine. Use many concrete examples and continue through at least fifteen numbered paragraphs.",
               "Write a long, detailed guide to recording and comparing local bird observations throughout a year. Use many concrete examples and continue through at least fifteen numbered paragraphs."]
        var ids: [String] = []
        for index in 0..<2 {
            try demand(lanes[index].controller.send(prompt: prompts[index], images: [], videos: [], docs: [],
                thread: threads[index], runtime: lanes[index].runtime), "actual-controller-send-refused")
            ids.append(try XCTUnwrap(lanes[index].controller.runControlID(for: threads[index])).uuid.uuidString)
        }
        return ids
    }

    @MainActor private func wait(lanes: [DualModelRuntimeOwners.Lane], trace: RealManagedTextProducerTrace,
        identity: ComputerAppProcessIdentity, store: ChatStore, deadline: ContinuousClock.Instant,
        until predicate: () -> Bool) async throws {
        while true {
            try demand(ContinuousClock.now < deadline && trace.snapshot().failure == nil
                && store.persistenceError == nil && lanes.allSatisfy { $0.controller.pendingApproval == nil }
                && ComputerAppProcessIdentity.live(bundleIdentifier: identity.bundleIdentifier, processID: identity.processID) == identity,
                "finite-source-owner-host-boundary-failed")
            if predicate() { return }
            try await Task.sleep(for: .milliseconds(50))
        }
    }

    @MainActor private func load(_ runtime: RuntimeCoordinator, model: DiscoveredModel, overall: ContinuousClock.Instant) async throws {
        try demand(ContinuousClock.now < overall, "overall-deadline-before-load")
        let deadline = min(overall, ContinuousClock.now.advanced(by: .seconds(300)))
        let task = Task { @MainActor in try await runtime.load(model) }
        let timer = Task { try await Task.sleep(until: deadline, clock: .continuous); task.cancel() }
        let result = await task.result
        timer.cancel(); _ = await timer.result
        try result.get()
        try demand(ContinuousClock.now < deadline, "joined-native-load-deadline")
    }

    private func pair(_ snapshot: RealManagedTextProducerTrace.Snapshot, round: Int) throws -> [RealManagedTextProducerTrace.Stream] {
        try demand(snapshot.failure == nil && snapshot.streams.count >= 2 * (round + 1), "missing-native-pair")
        return try ["primary", "secondary"].map { lane in
            let rows = snapshot.streams.filter { $0.binding.lane == lane }
            try demand(rows.count > round, "missing-native-lane")
            return rows[round]
        }
    }
    private func overlap(_ rows: [RealManagedTextProducerTrace.Stream]) throws {
        let a0 = try XCTUnwrap(rows[0].nativeSamples.first), a1 = try XCTUnwrap(rows[0].nativeSamples.last)
        let b0 = try XCTUnwrap(rows[1].nativeSamples.first), b1 = try XCTUnwrap(rows[1].nativeSamples.last)
        try demand(max(a0, b0) < min(a1, b1), "actual-native-sample-intervals-did-not-overlap")
    }
    @MainActor private func verifyRuns(_ rows: [RealManagedTextProducerTrace.Stream], expected: [String],
        threads: [ChatThread], models: [DiscoveredModel], fingerprints: [String]) throws {
        for index in 0..<2 {
            let binding = rows[index].binding
            try demand(binding.runID.uuidString == expected[index] && binding.modelIdentifier == models[index].id
                && binding.packageFingerprint == fingerprints[index] && binding.chatID == threads[index].id
                && binding.chatScope == threads[index].runtimeDescriptor.identity.scope, "actual-run-chat-package-origin-mismatch")
        }
    }
    private struct Answer: Codable {
        let chatID: UUID, choiceRevision: UUID
        let messageOrdinal: Int
        let timestampReferenceSeconds: Double
        let modelIdentifier: String, text: String, textSHA256: String, rawText: String, rawTextSHA256: String
    }
    @MainActor private func durableAnswers(threads: [ChatThread], expectedStatuses: [[AgentRunStatus]]) throws -> [[Answer]] {
        // A fresh context reads already committed controller output. No save is
        // performed here to rescue an otherwise uncommitted successful answer.
        let fresh = ModelContext(try XCTUnwrap(threads.first?.modelContext).container)
        fresh.autosaveEnabled = false
        let restored = try fresh.fetch(FetchDescriptor<ChatThread>())
        try demand(restored.count == 2, "exact-two-owned-durable-chats-required")
        return try threads.enumerated().map { index, original in
            let thread = try XCTUnwrap(restored.first { $0.id == original.id })
            let choice = try XCTUnwrap(ChatModelChoice.decode(thread.modelChoiceData))
            let originalChoice = try XCTUnwrap(ChatModelChoice.decode(original.modelChoiceData))
            try demand(choice == originalChoice, "durable-model-choice-differed")
            let statuses = thread.runRecords.sorted { $0.createdAt < $1.createdAt }.map(\.status)
            try demand(statuses == expectedStatuses[index], "durable-run-status-differed")
            let answers = thread.sortedMessages.filter { $0.role == "assistant" }
            try demand(answers.count == expectedStatuses[index].count, "durable-answer-count-differed")
            return try answers.enumerated().map { answerIndex, message in
                let text = message.content.trimmingCharacters(in: .whitespacesAndNewlines)
                try demand((!text.isEmpty || expectedStatuses[index][answerIndex] == .cancelled)
                    && text.utf8.count <= 128 * 1024, "bounded-durable-answer-required")
                return Answer(chatID: thread.id, choiceRevision: choice.revision,
                    messageOrdinal: answerIndex + 1, timestampReferenceSeconds: message.timestamp.timeIntervalSinceReferenceDate,
                    modelIdentifier: choice.modelIdentifier, text: text, textSHA256: digest(Data(text.utf8)),
                    rawText: message.content, rawTextSHA256: digest(Data(message.content.utf8)))
            }
        }
    }
    private struct Catalog: ModelCatalogScanning {
        let models: [DiscoveredModel]
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: models) }
    }
    private func encoder() -> JSONEncoder { let e = JSONEncoder(); e.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]; return e }
    private func publish(_ data: Data, name: String, output: URL) throws {
        try demand(data.count <= 4 * 1024 * 1024, "bounded-artifact-required")
        _ = try WorkspacePathPolicy(rootURL: output).createFileExclusively(at: name, data: data)
    }
    private func demand(_ condition: Bool, _ code: String) throws { if !condition { throw Failure(code: code) } }
    private func digest(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }
    private struct Failure: Error { let code: String }
}

private final class OverlapPreparedRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private let policy: WorkspacePathPolicy
    private var records: [RealCompactPreparedInputObservation] = []
    init(output: URL) { policy = WorkspacePathPolicy(rootURL: output) }
    func observe(_ value: RealCompactPreparedInputObservation) throws {
        lock.lock(); defer { lock.unlock() }
        let sameBackend = records.filter { $0.backend == value.backend }
        guard records.count < 4, value.ordinal == sameBackend.count + 1, value.ordinal <= 2,
              value.toolNames.isEmpty, value.toolSchemaJSON == "[]", !value.hasMedia,
              !value.preparedTokenIDs.isEmpty, value.preparedTokenIDs.count <= 3072 else { throw Failure() }
        let e = JSONEncoder(); e.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let data = try e.encode(value)
        guard data.count <= 512 * 1024 else { throw Failure() }
        _ = try policy.createFileExclusively(at: name(value), data: data)
        records.append(value)
    }
    func snapshot() -> [RealCompactPreparedInputObservation] { lock.lock(); defer { lock.unlock() }; return records }
    func verify(round: Int, models: [DiscoveredModel], fingerprints: [String], sentinel: String, absent: String?) throws {
        let rows = snapshot()
        for index in 0..<2 {
            let backend: RealCompactPreparedInputObservation.Backend = index == 0 ? .mlx : .gguf
            guard let value = rows.first(where: { $0.backend == backend && $0.ordinal == round }),
                  value.modelIdentifier == models[index].id, value.packageFingerprint == fingerprints[index],
                  let logical = try JSONSerialization.jsonObject(with: value.logicalInputJSON) as? [String: Any],
                  let system = logical["systemPrompt"] as? String, system.contains(sentinel),
                  absent.map({ !system.contains($0) }) ?? true else { throw Failure() }
            if backend == .gguf {
                guard let data = value.formattedPromptUTF8, let text = String(data: data, encoding: .utf8),
                      text.contains(sentinel) else { throw Failure() }
            }
        }
    }
    func index() throws -> [[String: Any]] {
        let e = JSONEncoder(); e.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return try snapshot().map { value in
            ["backend": value.backend.rawValue, "ordinal": value.ordinal, "recordPath": name(value),
             "recordSHA256": sha(try e.encode(value)), "logicalInputSHA256": sha(value.logicalInputJSON),
             "toolSchemaSHA256": sha(Data(value.toolSchemaJSON.utf8)),
             "tokenIDsCanonicalJSONSHA256": sha(try e.encode(value.preparedTokenIDs)),
             "formattedPromptSHA256": value.formattedPromptUTF8.map(sha) as Any? ?? NSNull()]
        }
    }
    private func name(_ value: RealCompactPreparedInputObservation) -> String { "prepared-\(value.backend.rawValue)-\(value.ordinal).json" }
    private func sha(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }
    private struct Failure: Error {}
}

@MainActor private final class OverlapMemoryTelemetry {
    struct Sample: Codable {
        let uptime: Double, systemUsedBytes: UInt64, physicalBytes: UInt64
        let mlxActiveBytes: Int, mlxCacheBytes: Int, mlxPeakBytes: Int
        let metalAllocatedBytes: UInt64, recommendedWorkingSetBytes: UInt64, reservedBytes: UInt64
        let processResidentBytes: UInt64?, processFootprintBytes: UInt64?, taskVMResult: Int32
    }
    struct PhaseEvent: Codable {
        let ordinal: Int
        let sample: Sample
        // Passive self-task diagnostics; unavailable values never become zero or admission credit.
        let processResidentBytes: UInt64?, processFootprintBytes: UInt64?
        let taskVMResult: Int32, phase: String
    }
    private let owners: DualModelRuntimeOwners
    private let device: MTLDevice
    private(set) var samples: [Sample] = []
    private(set) var phaseEvents: [PhaseEvent] = []
    private(set) var failure: String?
    init(owners: DualModelRuntimeOwners) throws {
        self.owners = owners
        guard let device = MTLCreateSystemDefaultDevice() else { throw Failure() }
        self.device = device
    }
    // Called only with source-defined labels at actual awaited fixture boundaries.
    // No loader callback, timer delay, retry, native action, or extra model is introduced.
    func recordPhase(_ value: String) {
        guard phaseEvents.count < 32, value.utf8.count <= 64 else { return }
        let taskMemory = selfTaskMemory()
        let priorCount = samples.count
        sample()
        if samples.count == priorCount + 1, let last = samples.last {
            phaseEvents.append(.init(ordinal: phaseEvents.count, sample: last,
                processResidentBytes: taskMemory.resident, processFootprintBytes: taskMemory.footprint,
                taskVMResult: taskMemory.result, phase: value))
        }
    }
    private func selfTaskMemory() -> (resident: UInt64?, footprint: UInt64?, result: Int32) {
        var info = task_vm_info_data_t()
        let capacity = MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size
        var count = mach_msg_type_number_t(capacity)
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: capacity) { rebound in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), rebound, &count)
            }
        }
        // Do not read a field from an older, shorter successful kernel reply.
        let footprintEnd = MemoryLayout<task_vm_info_data_t>.offset(of: \.phys_footprint)
            .map { $0 + MemoryLayout.size(ofValue: info.phys_footprint) }
        guard result == KERN_SUCCESS, let footprintEnd,
              Int(count) * MemoryLayout<integer_t>.size >= footprintEnd else {
            return (nil, nil, result)
        }
        return (UInt64(info.resident_size), UInt64(info.phys_footprint), result)
    }
    func sample() {
        guard failure == nil else { return }
        guard samples.count < 9000, let used = SystemMemoryMetrics.usedPhysicalBytes(), used > 0,
              device.recommendedMaxWorkingSetSize > 0 else { failure = "bounded-fresh-memory-telemetry-unavailable"; return }
        let snapshot = Memory.snapshot()
        let process = selfTaskMemory()
        samples.append(.init(uptime: ProcessInfo.processInfo.systemUptime, systemUsedBytes: used,
            physicalBytes: ProcessInfo.processInfo.physicalMemory, mlxActiveBytes: snapshot.activeMemory,
            mlxCacheBytes: snapshot.cacheMemory, mlxPeakBytes: snapshot.peakMemory,
            metalAllocatedBytes: UInt64(device.currentAllocatedSize), recommendedWorkingSetBytes: device.recommendedMaxWorkingSetSize,
            reservedBytes: owners.admission.reservedBytes, processResidentBytes: process.resident,
            processFootprintBytes: process.footprint, taskVMResult: process.result))
    }
    private struct Failure: Error {}
}
@MainActor private final class TokenizerOnlyMemoryTelemetry {
    struct Sample: Codable {
        let ordinal: Int, phase: String, uptime: Double
        let processResidentBytes: UInt64, processFootprintBytes: UInt64, systemUsedBytes: UInt64
        let mlxActiveBytes: Int, mlxCacheBytes: Int, mlxPeakBytes: Int, metalAllocatedBytes: UInt64
    }
    private let device: MTLDevice
    private(set) var samples: [Sample] = []
    init() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw Failure() }
        self.device = device
    }
    func record(_ phase: String) throws {
        guard samples.count < 32, phase.utf8.count <= 96,
              let used = SystemMemoryMetrics.usedPhysicalBytes() else { throw Failure() }
        var info = task_vm_info_data_t()
        let capacity = MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size
        var count = mach_msg_type_number_t(capacity)
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: capacity) { rebound in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), rebound, &count)
            }
        }
        let footprintEnd = MemoryLayout<task_vm_info_data_t>.offset(of: \.phys_footprint)
            .map { $0 + MemoryLayout.size(ofValue: info.phys_footprint) }
        guard result == KERN_SUCCESS, let footprintEnd,
              Int(count) * MemoryLayout<integer_t>.size >= footprintEnd else { throw Failure() }
        let snapshot = Memory.snapshot()
        samples.append(.init(ordinal: samples.count, phase: phase, uptime: ProcessInfo.processInfo.systemUptime,
            processResidentBytes: UInt64(info.resident_size), processFootprintBytes: UInt64(info.phys_footprint),
            systemUsedBytes: used, mlxActiveBytes: snapshot.activeMemory, mlxCacheBytes: snapshot.cacheMemory,
            mlxPeakBytes: snapshot.peakMemory, metalAllocatedBytes: UInt64(device.currentAllocatedSize)))
    }
    private struct Failure: Error {}
}

#endif
