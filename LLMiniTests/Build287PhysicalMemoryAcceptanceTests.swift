import CryptoKit
import Darwin
import Foundation
import MLX
import SwiftData
import XCTest
@testable import LLMini

#if DEBUG
/// Opt-in production ChatController/Agent/MLX acceptance. Short cancellation
/// probes inject a policy budget. The long run uses bounded evaluated MLX
/// ballast or organic pressure with unmodified telemetry and production kernels.
final class Build287PhysicalMemoryAcceptanceTests: XCTestCase {
    @MainActor
    func testActualAgentMemoryWaitStopUnloadAndLongCalculator() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_MEMORY_ACCEPTANCE"] == "1" else {
            throw XCTSkip("Explicit isolated physical memory acceptance required")
        }
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_TEST_PREF_ISOLATION"] == "1",
              env["LLMINI_MEMORY_EXCLUSIVE_HOST"] == "1", env["LLMINI_MEMORY_FS_SANDBOX"] == "1" else {
            throw Failure("isolated-preferences-and-filesystem-exclusive-host-required")
        }
        let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let output = URL(fileURLWithPath: try XCTUnwrap(env["LLMINI_MEMORY_OUTPUT"]), isDirectory: true).standardizedFileURL
        let privateRoot = repo.appendingPathComponent(".local", isDirectory: true)
        guard output.path.hasPrefix(privateRoot.path + "/"), output == output.resolvingSymlinksInPath(),
              !(try FileManager.default.contentsOfDirectory(atPath: output.path)).contains("receipt.json") else {
            throw Failure("fresh-private-evidence-directory-required")
        }
        let profileHome = URL(fileURLWithPath: try XCTUnwrap(env["HOME"]), isDirectory: true).standardizedFileURL
        guard profileHome.path.hasPrefix(output.path + "/"), env["CFFIXED_USER_HOME"] == profileHome.path,
              FileManager.default.homeDirectoryForCurrentUser.path == profileHome.path else {
            throw Failure("explicit-isolated-foundation-home-required")
        }
        // The launcher places this nonexistent canary outside its allowed
        // write roots. A false sandbox marker cannot authorize model loading.
        let deniedCanary = URL(fileURLWithPath: try XCTUnwrap(env["LLMINI_MEMORY_DENIED_CANARY"]))
        guard deniedCanary.deletingLastPathComponent() == repo,
              !FileManager.default.fileExists(atPath: deniedCanary.path) else {
            throw Failure("fresh-denied-write-canary-required")
        }
        do {
            try Data("test-only isolation probe".utf8).write(to: deniedCanary, options: .withoutOverwriting)
            try? FileManager.default.removeItem(at: deniedCanary)
            throw Failure("filesystem-sandbox-did-not-deny-write")
        } catch let error as Failure { throw error }
        catch {
            let denial = error as NSError
            let underlying = denial.userInfo[NSUnderlyingErrorKey] as? NSError
            let permissionDenied = (denial.domain == NSCocoaErrorDomain && denial.code == NSFileWriteNoPermissionError)
                || (denial.domain == NSPOSIXErrorDomain && [Int(EACCES), Int(EPERM)].contains(denial.code))
                || (underlying?.domain == NSPOSIXErrorDomain && [Int(EACCES), Int(EPERM)].contains(underlying?.code ?? 0))
            guard permissionDenied else { throw Failure("sandbox-canary-failed-without-permission-denial") }
        }
        let promptData = try Data(contentsOf: URL(fileURLWithPath: try XCTUnwrap(env["LLMINI_MEMORY_PROMPT"])))
        let promptSHA = Self.sha(promptData)
        guard let expectedPromptSHA = env["LLMINI_MEMORY_PROMPT_SHA256"],
              expectedPromptSHA.range(of: "^[a-f0-9]{64}$", options: .regularExpression) != nil,
              promptSHA == expectedPromptSHA,
              let prompt = String(data: promptData, encoding: .utf8) else { throw Failure("exact-prompt-binding-failed") }
        let duration = Double(env["LLMINI_MEMORY_DURATION_SECONDS"] ?? "4800") ?? 4800
        guard duration >= 4_800, duration <= 7_200 else { throw Failure("minimum-eighty-minute-run-required") }
        executionTimeAllowance = duration + 1_800
        let package = URL(fileURLWithPath: try XCTUnwrap(env["LLMINI_MEMORY_PACKAGE"]), isDirectory: true)
        let defaults = UserDefaults.standard
        let oldArguments = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
        defer { defaults.setVolatileDomain(oldArguments, forName: UserDefaults.argumentDomain) }
        let engine = LLMEngine()
        let store = try ChatStore(localStoreURL: output.appendingPathComponent("Chats.store"))
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), memoryStore: PersistentMemoryStore())
        runtime.chatAccess = store.persistence
        runtime.bindStructuredMemory(to: store)
        let controller = ChatController(appSkillLibrary: AppSkillLibrary(rootURL: output.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: output.appendingPathComponent("personas"), mutationAllowed: { false }),
            persistence: store.persistence)
        let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let physicalBallast = env["LLMINI_MEMORY_PHYSICAL_BALLAST"] != "0"
        let control = ControlledMemoryDeficit(output: output)
        var failure: Error?
        var receipts: [[String: Any]] = []
        var observedRecoveryIDs: Set<UUID> = []
        var observedRecovery: [[String: String]] = []
        func publish(_ value: Any, _ name: String) throws {
            try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys])
                .write(to: output.appendingPathComponent(name), options: .atomic)
        }
        func configureThread(_ label: String) throws -> ChatThread {
            let workspace = output.appendingPathComponent(label + "-workspace", isDirectory: true)
            try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: false)
            let thread = try store.createThread(mode: .local)
            thread.title = "Owned memory acceptance " + label
            thread.projectPath = workspace.path
            thread.projectContextEnabled = true
            thread.agentMode = true; thread.councilEnabled = false
            thread.workspaceAccessMode = .fullAccessAndCommands
            thread.thinkingEnabled = true; thread.reasoningStrengthStorage = "recommended:medium"
            thread.samplingStyleChoiceStorage = "agentDefault"
            thread.temperature = 0.6; thread.topP = 0.95; thread.topK = 0; thread.minP = 0; thread.seed = -1
            thread.repetitionPenalty = 0; thread.presencePenalty = 0; thread.frequencyPenalty = 0
            thread.repetitionContextSize = 20; thread.presenceContextSize = 20; thread.frequencyContextSize = 20
            thread.kvCacheMode = .off; thread.kvGroupSize = 64; thread.quantizedKVStart = 0; thread.maxKVSize = 4_096
            thread.maxTokens = 0
            try store.saveLocalChanges()
            return thread
        }
        func saveThread(_ thread: ChatThread, label: String) throws {
            try store.saveLocalChanges()
            for (i, record) in thread.runRecords.enumerated() {
                try record.runtimeStateData?.write(to: output.appendingPathComponent("\(label)-run-\(i).json"), options: .atomic)
                try record.generationMetricsData?.write(to: output.appendingPathComponent("\(label)-metrics-\(i).json"), options: .atomic)
                for entry in record.runtimeState?.executionTrace ?? [] where entry.summary.hasPrefix("Memory ") {
                    if observedRecoveryIDs.insert(entry.id).inserted {
                        observedRecovery.append(["threadID": thread.id.uuidString, "runID": record.id.uuidString,
                            "entryID": entry.id.uuidString, "summary": entry.summary,
                            "timestamp": ISO8601DateFormatter().string(from: entry.timestamp)])
                    }
                }
            }
            try publish(observedRecovery, "observed-durable-recovery.json")
            let messages = thread.sortedMessages.map { ["role": $0.role, "content": $0.content,
                "stoppedDisplay": $0.stoppedAgentPassDisplayText ?? ""] }
            try publish(messages, label + "-messages.json")
            try thread.contextInspectionData?.write(to: output.appendingPathComponent(label + "-inspection.json"), options: .atomic)
        }
        do {
            let inspection = try await engine._preflightPackageForTesting(at: try ModelSourceSelection.catalogRoot(for: package))
            guard inspection.isLoadable, inspection.format == .mlxSafetensors else { throw Failure("native-package-not-loadable") }
            let model = DiscoveredModel(inspection: inspection)
            var arguments = oldArguments
            arguments[ModelLoadMemory.contextKey] = [model.id: 65_536]
            arguments[ModelMemoryPolicy.key] = ModelMemoryPolicy.balanced.rawValue
            arguments[DefaultToolProtocol.preferenceKey] = [model.id: false]
            arguments[ReasoningBudgetPolicy.key] = 0
            defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)
            try publish(["kind": "production-controller-memory-acceptance", "sourceFileSHA256": Self.sha(try Data(contentsOf: URL(fileURLWithPath: #filePath))),
                "promptSHA256": promptSHA, "requestedContext": 65_536, "durationSeconds": duration,
                "shortProbeDeficit": "injected recommendation, actual OS and allocator counters retained",
                "longRunDeficit": physicalBallast ? "bounded evaluated MLX ballast; unmodified telemetry" : "organic pressure only",
                "physicalBallastEnabled": physicalBallast, "ballastChunkBytes": 64 * 1_024 * 1_024,
                "minimumRawHostHeadroomBytes": 512 * 1_024 * 1_024,
                "backend": "nativeMLX", "thinking": true, "samplingStyle": "agentDefault",
                "temperature": 0.6, "topP": 0.95, "topK": 0, "minP": 0, "seed": -1,
                "requestedKV": "off/64/0/4096", "permission": "fullAccessAndCommands",
                "baseline": try JSONSerialization.jsonObject(with: encoder.encode(NativeMLXRuntimeTelemetry.snapshot(
                    reserveBytes: ModelMemoryPolicy.balanced.reserve(physicalBytes: ProcessInfo.processInfo.physicalMemory))))], "configuration.json")
            try await runtime.load(model, memoryConfirmation: { request in
                guard request.estimate.context == 65_536 else { return .cancel }
                return .loadAnyway
            })
            guard engine.isModelLoaded, !engine.isGGUFLoaded, !engine.isExternalMLXLoaded,
                  engine.effectiveContextTokens == 65_536 else { throw Failure("actual-native-context-mismatch") }
            try await MLXAgentMemoryRecovery.$snapshotProviderForTesting.withValue({ try control.snapshot($0) }) {
                try await MLXAgentMemoryRecovery.$eventForTesting.withValue({ control.event($0, $1) }) {
                    for label in ["pause", "stop", "unload"] {
                        control.arm(label: label, tokenThreshold: 1, releasesAfterWaits: nil, mode: .policyBudget)
                        let thread = try configureThread(label)
                        guard controller.send(prompt: "Explain how a scientific calculator evaluates expressions, with detailed examples. Do not use tools.",
                            images: [], videos: [], docs: [], thread: thread, runtime: runtime) else { throw Failure("short-controller-send-refused") }
                        let deadline = Date().addingTimeInterval(600)
                        while control.waitCount == 0, controller.isActive(thread: thread), Date() < deadline {
                            try await Task.sleep(for: .milliseconds(100))
                        }
                        guard control.waitCount > 0, controller.isActive(thread: thread) else { throw Failure("real-producer-never-entered-wait-" + label) }
                        let start = Date()
                        if label == "pause" { await controller.pauseAndWait(using: runtime) }
                        else if label == "stop" { await controller.stopAndWait(using: runtime) }
                        else { try await runtime.unload() }
                        await engine.generationFinished()
                        let elapsed = Date().timeIntervalSince(start)
                        guard !controller.isGenerating, elapsed < 10,
                              label != "unload" || !engine.isModelLoaded else { throw Failure("wait-cancellation-did-not-join-" + label) }
                        if label == "pause" {
                            control.disarm()
                            try await Task.sleep(for: .seconds(2))
                            guard !controller.isGenerating, thread.runRecords.first?.status == .pausedByUser else {
                                throw Failure("manual-pause-was-not-preserved-after-budget-recovery")
                            }
                        }
                        try saveThread(thread, label: label)
                        try control.flush()
                        receipts.append(["stage": label, "waits": control.waitCount, "secondsToJoin": elapsed,
                            "joined": true, "loadedAfter": engine.isModelLoaded])
                        control.disarm()
                    }
                    try await runtime.load(model, memoryConfirmation: { $0.estimate.context == 65_536 ? .loadAnyway : .cancel })
                    guard engine.effectiveContextTokens == 65_536 else { throw Failure("reload-context-mismatch") }
                    let thread = try configureThread("calculator")
                    control.arm(label: "calculator", tokenThreshold: 128, releasesAfterWaits: 3,
                        mode: physicalBallast ? .physicalBallast : .observeOnly)
                    let start = Date()
                    guard controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime) else {
                        throw Failure("exact-calculator-send-refused")
                    }
                    var nextSave = Date()
                    var recoveryCaptureUntil = Date.distantPast
                    var lastRecoveryWaits = 0, lastRecoveryResumes = 0
                    while controller.isActive(thread: thread), Date().timeIntervalSince(start) < duration {
                        if controller.pendingApproval != nil { throw Failure("unexpected-owner-decision-required") }
                        if let reason = control.physicalAbortReason { throw Failure("physical-deficit-not-safely-exercised-" + reason) }
                        let recoveryWaits = control.waitCount, recoveryResumes = control.resumeCount
                        if recoveryWaits != lastRecoveryWaits || recoveryResumes != lastRecoveryResumes {
                            lastRecoveryWaits = recoveryWaits; lastRecoveryResumes = recoveryResumes
                            nextSave = .distantPast
                            recoveryCaptureUntil = Date().addingTimeInterval(3)
                        }
                        if Date() >= nextSave {
                            try saveThread(thread, label: "calculator-live")
                            try control.flush()
                            try publish(["elapsedSeconds": Date().timeIntervalSince(start),
                                "generatedTokensInPass": engine.liveGenerationTokenProgress.count,
                                "effectiveContext": engine.effectiveContextTokens ?? 0,
                                "effectiveKVBits": engine.agentEffectiveKVBits as Any? ?? NSNull(),
                                "controlledWaits": control.waitCount, "controlledResumes": control.resumeCount,
                                "runStatus": thread.runRecords.first?.status.rawValue ?? "unknown"], "progress.json")
                            // Recovery notifications precede the awaited durable
                            // diagnostics flush. Poll through that flush so the
                            // bounded trace cannot age out between ten-second saves.
                            nextSave = Date().addingTimeInterval(Date() < recoveryCaptureUntil ? 0.25 : 10)
                        }
                        try await Task.sleep(for: .milliseconds(250))
                    }
                    let elapsed = Date().timeIntervalSince(start)
                    let endedBeforeLimit = !controller.isActive(thread: thread)
                    let beforeStopStatus = thread.runRecords.first?.status.rawValue ?? "unknown"
                    if controller.isActive(thread: thread) { await controller.stopAndWait(using: runtime) }
                    await engine.generationFinished()
                    control.disarm()
                    try saveThread(thread, label: "calculator")
                    let state = thread.runRecords.first?.runtimeState
                    let summaries = observedRecovery.filter { $0["threadID"] == thread.id.uuidString }.compactMap { $0["summary"] }
                    let lateRecoveryRecorded = summaries.contains { $0.contains("Memory waiting") }
                        && summaries.contains { $0.contains("Memory resumed") }
                    receipts.append(["stage": "calculator", "elapsedSeconds": elapsed, "endedBeforeLimit": endedBeforeLimit,
                        "statusBeforeTestStop": beforeStopStatus, "controlledWaits": control.waitCount,
                        "controlledResumes": control.resumeCount, "lateRecoveryRecorded": lateRecoveryRecorded,
                        "actualDeficitObserved": control.actualDeficitObserved, "physicalBallast": control.physicalReceipt,
                        "toolCount": state?.toolHistory.count ?? 0,
                        "calculatorCompletion": "requires independent artifact/build/test verification",
                        "joined": !controller.isGenerating])
                    try publish(receipts, "stages.json")
                    guard control.waitCount >= 3, control.resumeCount > 0, lateRecoveryRecorded,
                          control.actualDeficitObserved, control.physicalAbortReason == nil else {
                        throw Failure("actual-production-memory-recovery-not-proven")
                    }
                    guard elapsed >= duration || beforeStopStatus == AgentRunStatus.completed.rawValue else {
                        throw Failure("agent-ended-early-without-completion-" + beforeStopStatus)
                    }
                }
            }
        } catch { failure = error }
        if controller.isGenerating { await controller.stopAndWait(using: runtime) }
        await engine.generationFinished()
        do { try await runtime.unload() } catch { if failure == nil { failure = error } }
        control.disarm()
        try control.flush()
        try publish(["passedRuntimeGates": failure == nil, "failure": failure.map(String.init(describing:)) as Any? ?? NSNull(),
            "joined": !controller.isGenerating && !engine.isModelLoaded, "stages": receipts,
            "calculatorAcceptance": "independent artifact verification required; no manual source repairs"], "receipt.json")
        if let failure { throw failure }
        XCTAssertFalse(controller.isGenerating)
        XCTAssertFalse(engine.isModelLoaded)
    }

    private static func sha(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }
    private struct Failure: Error, CustomStringConvertible {
        let description: String
        init(_ description: String) { self.description = description }
    }
}

private final class ControlledMemoryDeficit: @unchecked Sendable {
    enum Mode: String { case policyBudget, physicalBallast, observeOnly }
    private let lock = NSLock()
    private let output: URL
    private var label = "idle", threshold = Int.max, releasesAfter: Int?
    private var mode: Mode = .policyBudget
    private var active = false, injected = false, allocationPermit = false, waits = 0, resumes = 0
    private var observations: [NativeMLXMemoryPlanner.Snapshot] = []
    private var events: [[String: String]] = []
    private var allocations: [[String: String]] = []
    // Strong references keep these real, evaluated allocations live across the
    // production owner's async wait. They are never model/cache state.
    private var ballast: [MLXArray] = []
    private var heldBytes: UInt64 = 0, peakHeldBytes: UInt64 = 0, totalAllocatedBytes: UInt64 = 0
    private var actualDeficit = false, abortReason: String?
    private var lastSample = Date.distantPast
    private let chunk: UInt64 = 64 * 1_024 * 1_024
    private let hostFloor: UInt64 = 512 * 1_024 * 1_024
    init(output: URL) { self.output = output }
    var waitCount: Int { lock.withLock { waits } }
    var resumeCount: Int { lock.withLock { resumes } }
    var actualDeficitObserved: Bool { lock.withLock { actualDeficit } }
    var physicalAbortReason: String? { lock.withLock { abortReason } }
    var physicalReceipt: [String: Any] {
        lock.withLock {
            ["mode": mode.rawValue, "heldBytes": heldBytes, "peakHeldBytes": peakHeldBytes,
             "totalAllocatedBytes": totalAllocatedBytes, "actualDeficitObserved": actualDeficit,
             "abortReason": abortReason as Any? ?? NSNull()]
        }
    }
    func arm(label: String, tokenThreshold: Int, releasesAfterWaits: Int?, mode: Mode) {
        releaseBallast(reason: "arm")
        lock.withLock {
            self.label = label; threshold = tokenThreshold; releasesAfter = releasesAfterWaits
            self.mode = mode; active = true; injected = false; allocationPermit = false; waits = 0; resumes = 0
            peakHeldBytes = 0; totalAllocatedBytes = 0; actualDeficit = false; abortReason = nil
        }
    }
    // Called by the harness only before starting or after joining the producer.
    func disarm() {
        lock.withLock { active = false }
        releaseBallast(reason: "disarm")
    }
    func event(_ event: String, _ count: Int) {
        let release = lock.withLock {
            if event == "decode", active, count >= threshold, resumes == 0 {
                injected = true
                if mode == .physicalBallast { allocationPermit = true }
            }
            if event == "waiting", active, injected {
                waits += 1
                if mode == .physicalBallast { allocationPermit = true }
                // This notification follows the production refusal based on
                // the unchanged snapshot. Workspace may exceed 64 MiB.
                if mode != .policyBudget { actualDeficit = true }
            }
            if event == "resumed", active, injected { resumes += 1 }
            if event != "decode" {
                events.append(["stage": label, "event": event, "count": String(count), "mode": mode.rawValue,
                    "timestamp": ISO8601DateFormatter().string(from: Date())])
            }
            return event == "resumed" && active && injected
        }
        if release { releaseBallast(reason: "resumed") }
    }
    func snapshot(_ actual: NativeMLXMemoryPlanner.Snapshot) throws -> NativeMLXMemoryPlanner.Snapshot {
        let state = lock.withLock {
            record(actual)
            let permit = allocationPermit
            if active && injected && mode == .physicalBallast { allocationPermit = false }
            return (enabled: active && injected && resumes == 0, mode: mode, allocationPermit: permit,
                    release: releasesAfter.map { waits >= $0 } == true, aborted: abortReason)
        }
        guard state.enabled else { return actual }
        if Task.isCancelled { releaseBallast(reason: "cancelled"); throw CancellationError() }
        if state.release {
            releaseBallast(reason: "required-waits-observed")
            let fresh = NativeMLXRuntimeTelemetry.snapshot(reserveBytes: actual.reserveBytes)
            lock.withLock { record(fresh, force: true) }
            return fresh
        }
        if state.mode == .policyBudget {
            var constrained = actual
            constrained.recommendedWorkingSetBytes = actual.allocatorActiveBytes + actual.allocatorCacheBytes
            return constrained
        }
        if let reason = state.aborted { throw BallastFailure(reason: reason) }
        guard state.mode == .physicalBallast, state.allocationPermit else { return actual }
        // At most one evaluated chunk per decode/wait boundary, even when
        // admission takes several telemetry readings. Later snapshots cannot
        // add ballast after a successful plan or during a conversion check.
        // The sole producer keeps
        // ownership, while main-actor Stop/readers never wait for an MLX eval
        // under the metadata lock. Actual telemetry admits any intervening work.
        Memory.clearCache()
        let before = NativeMLXRuntimeTelemetry.snapshot(reserveBytes: actual.reserveBytes)
        lock.withLock { record(before, force: true) }
        guard let host = before.hostHeadroomBytes, let allocator = before.allocatorHeadroomBytes,
              before.availableBytes != nil else { try abort("telemetry-unavailable", before) }
        guard host >= hostFloor else { try abort("raw-host-floor", before) }
        guard before.pressure != .critical else { try abort("critical-pressure-observed", before) }
        if before.pressure == .warning || allocator < chunk {
            lock.withLock { allocationEvent("actual-deficit-held", snapshot: before) }
            return before
        }
        guard before.pressure == .normal else { try abort("pressure-unknown", before) }
        guard host - hostFloor >= chunk, allocator >= chunk else {
            try abort("safe-allocation-limit-before-deficit", before)
        }
        if Task.isCancelled { releaseBallast(reason: "cancelled-before-eval"); throw CancellationError() }
        do {
            let buffer = try MLX.withError {
                let array = MLXArray.zeros([Int(chunk / 4)], dtype: .int32)
                eval(array)
                return array
            }
            lock.withLock {
                ballast.append(buffer)
                heldBytes += UInt64(buffer.nbytes)
                totalAllocatedBytes += UInt64(buffer.nbytes)
                peakHeldBytes = max(peakHeldBytes, heldBytes)
            }
        } catch { try abort("ballast-allocation-failed", before) }
        let after = NativeMLXRuntimeTelemetry.snapshot(reserveBytes: actual.reserveBytes)
        lock.withLock {
            record(after, force: true)
            allocationEvent("allocated-evaluated-chunk", snapshot: after)
        }
        if Task.isCancelled { releaseBallast(reason: "cancelled-after-eval"); throw CancellationError() }
        guard let hostAfter = after.hostHeadroomBytes, after.availableBytes != nil else {
            try abort("telemetry-unavailable-after-eval", after)
        }
        guard hostAfter >= hostFloor else { try abort("raw-host-floor-after-eval", after) }
        guard after.pressure != .critical else { try abort("critical-pressure-after-eval", after) }
        return after
    }
    private struct BallastFailure: Error { let reason: String }
    private func abort(_ reason: String, _ snapshot: NativeMLXMemoryPlanner.Snapshot) throws -> Never {
        lock.withLock {
            abortReason = reason
            allocationEvent("aborted-" + reason, snapshot: snapshot)
        }
        releaseBallast(reason: reason)
        let measured = NativeMLXRuntimeTelemetry.snapshot(reserveBytes: snapshot.reserveBytes)
        lock.withLock { record(measured, force: true) }
        // The throwing DEBUG provider propagates through the production owner
        // before another model kernel; no fabricated non-admission is needed.
        throw BallastFailure(reason: reason)
    }
    private func releaseBallast(reason: String) {
        var retired: [MLXArray] = lock.withLock {
            guard !ballast.isEmpty else { return [] }
            let result = ballast
            ballast = []
            heldBytes = 0
            allocations.append(["stage": label, "event": "released-" + reason,
                "heldBytes": "0", "timestamp": ISO8601DateFormatter().string(from: Date())])
            return result
        }
        guard !retired.isEmpty else { return }
        retired.removeAll(keepingCapacity: false)
        Memory.clearCache()
    }
    private func allocationEvent(_ event: String, snapshot: NativeMLXMemoryPlanner.Snapshot) {
        allocations.append(["stage": label, "event": event, "heldBytes": String(heldBytes),
            "allocatorActiveBytes": String(snapshot.allocatorActiveBytes),
            "allocatorCacheBytes": String(snapshot.allocatorCacheBytes),
            "allocatorHeadroomBytes": snapshot.allocatorHeadroomBytes.map(String.init) ?? "unavailable",
            "hostHeadroomBytes": snapshot.hostHeadroomBytes.map(String.init) ?? "unavailable",
            "recommendedWorkingSetBytes": snapshot.recommendedWorkingSetBytes.map(String.init) ?? "unavailable",
            "pressure": snapshot.pressure.rawValue,
            "timestamp": ISO8601DateFormatter().string(from: snapshot.sampledAt)])
    }
    private func record(_ snapshot: NativeMLXMemoryPlanner.Snapshot, force: Bool = false) {
        if force || snapshot.sampledAt.timeIntervalSince(lastSample) >= 1 {
            observations.append(snapshot); lastSample = snapshot.sampledAt
        }
    }
    func flush() throws {
        let captured = lock.withLock { (observations, events, allocations) }
        let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(captured.0).write(to: output.appendingPathComponent("actual-memory-samples.json"), options: .atomic)
        try encoder.encode(captured.1).write(to: output.appendingPathComponent("controlled-recovery-events.json"), options: .atomic)
        try encoder.encode(captured.2).write(to: output.appendingPathComponent("physical-allocation-events.json"), options: .atomic)
    }
}
#endif
