import Foundation
import AppKit
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

@MainActor
final class ModelResourceTests: XCTestCase {
    func testSleepingProductionIdleMonitorWakesWhenOwnerReportsPressure() async throws {
        let store = try ChatStore(unavailableReason: "Idle pressure fixture")
        let root = TestFixtureDirectory.root.appendingPathComponent("IdlePressure-\(UUID())")
        let owners = try DualModelRuntimeOwners(store: store,
            appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas")),
            sharedMemoryStore: PersistentMemoryStore())
        let sample = runtime()
        let runtime = owners.primary.runtime
        runtime.engine._installLoadedMetadataForTesting(try XCTUnwrap(sample.engine.loadedModel),
            tokensPerSecond: 1, simulatesLoadedContainer: true)
        await sample.engine.unload()
        runtime.releaseAgentContinuity(runID: UUID(), keepsModelForFollowUp: true)
        runtime.noteModelActivity(at: Date().addingTimeInterval(-121))
        XCTAssertGreaterThan(try XCTUnwrap(runtime.nextModelIdleUnloadAt).timeIntervalSinceNow, 800)
        let monitor = Task { await runtime.monitorModelIdleUnload() }
        await Task.yield()
        owners.noteMemoryPressure(true)
        let deadline = Date().addingTimeInterval(2)
        while runtime.engine.isModelLoaded && Date() < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        monitor.cancel()
        await monitor.value
        XCTAssertFalse(runtime.engine.isModelLoaded, "The production pressure callback must wake the sleeping follow-up deadline")
        XCTAssertTrue(runtime.resources.fallbackMemoryPressure)
        owners.noteMemoryPressure(false)
        try await owners.shutdown()
        try store.shutdown()
    }

    func testSystemMonitoringDoesNotRetainItsResourceOwner() async {
        weak var released: ModelResourceState?
        autoreleasepool {
            let resources = ModelResourceState()
            released = resources
            resources.startSystemMonitoring(needsMemoryPressureSource: true)
        }
        XCTAssertNil(released, "System callbacks must not retain the actor owning resource admission")
        NotificationCenter.default.post(name: ProcessInfo.thermalStateDidChangeNotification, object: nil)
        await Task.yield()
        XCTAssertNil(released)
    }

    private let interruption = AgentGenerationWatchdogPolicy.Interruption.silentPassSeconds(1800)

    private func runtime(loaded: Bool = true) -> RuntimeCoordinator {
        let engine = LLMEngine()
        if loaded {
            let model = DiscoveredModel(name: "Resource fixture", inspection: ModelPackageInspection(
                canonicalURL: TestFixtureDirectory.root.appendingPathComponent("resource-model-\(UUID())"),
                format: .mlxSafetensors, architecture: "qwen3", kind: .llm,
                capabilities: .init(toolCalling: .declared), weightLayout: .single("model.safetensors"),
                sizeBytes: 1, incompatibilities: [], preOpensThinking: false, directEntryCount: 1,
                isModelPackage: true))
            engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        }
        return RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
    }

    private func watchdogRun(_ runtime: RuntimeCoordinator,
                             cleanup: @escaping RunSupervisor.Cleanup = { _, _ in }) async throws {
        let failure = interruption
        let handle = try runtime.startRun(operation: { _ in
            throw ToolExecutionError.generationWatchdogReached(failure)
        }, cleanup: cleanup)
        guard case .failed = try await runtime.wait(for: handle) else { return XCTFail("Expected watchdog stop") }
    }

    func testSeriousThermalStateDoesNotDelayAgentWork() async throws {
        let runtime = runtime()
        runtime.resources.thermalSource = { .serious }
        runtime.resources.refreshThermalState()
        var entered = false
        let handle = try runtime.startRun(operation: { _ in entered = true })
        let outcome = try await runtime.wait(for: handle)
        XCTAssertEqual(outcome, .completed)
        XCTAssertTrue(entered)
        XCTAssertTrue(runtime.engine.isModelLoaded)
        await runtime.engine.unload()
    }

    func testCriticalThermalStateStillAllowsUserStopToJoinActiveWork() async throws {
        let runtime = runtime()
        runtime.resources.thermalSource = { .critical }
        var entered = false
        let handle = try runtime.startRun(operation: { _ in
            entered = true
            try await Task.sleep(for: .seconds(30))
        })
        while !entered { await Task.yield() }
        XCTAssertTrue(runtime.cancel(runID: handle.id))
        let outcome = try await runtime.wait(for: handle)
        XCTAssertEqual(outcome, .cancelled)
        XCTAssertTrue(entered)
        XCTAssertFalse(runtime.runSupervisor.hasActiveRun)
        XCTAssertTrue(runtime.engine.isModelLoaded)
        await runtime.engine.unload()
    }

    func testThermalStateDoesNotReplaceTheActualBackendError() async throws {
        let runtime = runtime()
        runtime.resources.thermalSource = { .serious }
        XCTAssertThrowsError(try runtime.engine.ggufStream(messages: [], temperature: 0, topP: 1,
            maximumOutputTokens: 10)) { XCTAssertFalse($0 is ModelResourceState.AdmissionError) }
        XCTAssertThrowsError(try runtime.engine.compactionStream(transcript: "fixture")) {
            XCTAssertFalse($0 is ModelResourceState.AdmissionError)
        }
        XCTAssertEqual(runtime.engine.phase, .ready)
        await runtime.engine.unload()
    }

    func testCriticalThermalStateDoesNotHideARealModelLoadingError() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let fixture = runtime()
            let model = try XCTUnwrap(fixture.engine.loadedModel)
            await fixture.engine.unload()
            let runtime = runtime(loaded: false)
            runtime.resources.thermalSource = { .critical }
            do {
                try await runtime.load(model)
                XCTFail("The missing fixture package must fail normally")
            } catch {
                XCTAssertFalse(error is CancellationError)
                XCTAssertNotNil(runtime.engine.errorMessage)
            }
            XCTAssertFalse(runtime.engine.isModelLoaded)
            XCTAssertFalse(runtime.runSupervisor.hasActiveRun)
        }
    }

    func testUnloadingIdleLaneForPressureDoesNotTouchOtherActiveLane() async throws {
        let idle = runtime(), active = runtime()
        var started = false
        let handle = try active.startRun(operation: { _ in
            started = true
            try await Task.sleep(for: .seconds(30))
        })
        while !started { await Task.yield() }
        try await idle.unloadForResources()
        XCTAssertFalse(idle.engine.isModelLoaded)
        XCTAssertTrue(active.engine.isModelLoaded)
        XCTAssertEqual(active.runSupervisor.state, .running(handle.id))
        _ = active.cancel(runID: handle.id)
        _ = try await active.wait(for: handle)
        await active.engine.unload()
    }

    func testSustainedPressureOffersIdleUnloadButNeverCancelsActiveTask() async throws {
        let runtime = runtime()
        var now: TimeInterval = 0
        var pressure = true
        runtime.systemMemoryPressure = { pressure }
        runtime.resources.uptime = { now }
        runtime.refreshResourceState()
        XCTAssertFalse(runtime.resources.sustainedMemoryPressure)
        now = 10
        runtime.refreshResourceState()
        XCTAssertTrue(runtime.resources.sustainedMemoryPressure)
        XCTAssertTrue(runtime.canUnloadForResources)
        var entered = false
        let handle = try runtime.startRun(operation: { _ in
            entered = true
            try await Task.sleep(for: .seconds(30))
        })
        while !entered { await Task.yield() }
        XCTAssertFalse(runtime.canUnloadForResources)
        do { try await runtime.unloadForResources(); XCTFail("Must not cancel an active task") }
        catch { XCTAssertEqual(error as? RuntimeCoordinator.MemorySaveError, .busy) }
        XCTAssertTrue(runtime.engine.isModelLoaded)
        XCTAssertEqual(runtime.runSupervisor.state, .running(handle.id))
        _ = runtime.cancel(runID: handle.id)
        _ = try await runtime.wait(for: handle)
        pressure = false
        runtime.refreshResourceState()
        XCTAssertFalse(runtime.resources.sustainedMemoryPressure)
        try await runtime.unloadForResources()
        XCTAssertFalse(runtime.engine.isModelLoaded)
    }

    func testLegacyWatchdogErrorsDoNotUnloadOrCloseAdmission() async throws {
        let runtime = runtime()
        var cleaned = 0
        for _ in 0..<3 {
            try await watchdogRun(runtime, cleanup: { _, _ in
                XCTAssertTrue(runtime.engine.isModelLoaded)
                await Task.yield()
                cleaned += 1
            })
        }
        XCTAssertEqual(cleaned, 3)
        XCTAssertTrue(runtime.engine.isModelLoaded)
        XCTAssertEqual(runtime.consecutiveWatchdogInterruptions, 0)
        XCTAssertNil(runtime.watchdogNotice)
        let healthy = try runtime.startRun(operation: { _ in })
        let outcome = try await runtime.wait(for: healthy)
        XCTAssertEqual(outcome, .completed)
        await runtime.engine.unload()
    }

    func testRepeatedLengthCutsContinueUntilAnAnswerWithoutUnloading() async throws {
        for backend in [AgentTurnBackend.mlx, .gguf] {
            let runtime = runtime()
            var passes = 0
            var joins = 0
            var nudges = 0
            let adapter = AgentTurnAdapter(generate: { _ in
                try await runtime.waitForHeavyOperation()
                passes += 1
                if passes < 8 {
                    return .init(transcriptText: "", visibleText: "", stop: .length)
                }
                return .init(transcriptText: "Finished.", visibleText: "Finished.", stop: .stop)
            }, apply: { _ in }, finishPass: { _ in joins += 1 },
                observePass: { pass in
                    XCTAssertGreaterThanOrEqual(joins, passes)
                    runtime.observeModelPass(pass)
                })
            let handle = try runtime.startRun(operation: { _ in
                let answer = try await AgentTurnDriver.run(profile: .parent(backend: backend), adapter: adapter,
                    authority: .init(dispatch: { _ in "unused" }, onActivity: { state, text in
                        XCTAssertEqual(text, AgentTurnDriver.continuationNudge)
                        XCTAssertEqual(state, .text("Finishing…"))
                        nudges += 1
                    }))
                XCTAssertEqual(answer, "Finished.")
            })
            let outcome = try await runtime.wait(for: handle)
            XCTAssertEqual(outcome, .completed)
            XCTAssertEqual(passes, 8)
            XCTAssertEqual(joins, 8)
            XCTAssertEqual(nudges, 7)
            XCTAssertTrue(runtime.engine.isModelLoaded)
            XCTAssertNil(runtime.watchdogNotice)
            await runtime.engine.unload()
        }
    }

    func testNativeThemeRestartAndResourceStatus() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let mode = env["LLMINI_BUILD227_THEME_UI"], ["choose", "reopen"].contains(mode),
              let raw = env["LLMINI_BUILD227_THEME_EVIDENCE"] else {
            throw XCTSkip("Opt in to native theme controls, isolated preference restart and resource status")
        }
        let evidence = URL(fileURLWithPath: raw).standardizedFileURL
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        XCTAssertTrue(evidence.path.hasPrefix(root.appendingPathComponent(".local/verification/").path))
        try FileManager.default.createDirectory(at: evidence, withIntermediateDirectories: true)
        let suite = evidence.deletingLastPathComponent().appendingPathComponent("theme-preferences").path
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        var retainForRestart = false
        defer {
            if !retainForRestart {
                defaults.removePersistentDomain(forName: suite)
                defaults.synchronize()
            }
        }
        if mode == "choose" { AppThemePolicy.choose(.system, defaults: defaults) }
        else { XCTAssertEqual(AppThemePolicy.chosen(defaults: defaults), .dark) }
        let original = NSApplication.shared.appearance
        AppThemePolicy.apply(AppThemePolicy.chosen(defaults: defaults))
        defer { NSApplication.shared.appearance = original }
        let runtime = runtime()
        runtime.engine.refreshSystemMemory()
        runtime.resources.thermalSource = { .serious }
        runtime.resources.refreshThermalState()
        var uptime: TimeInterval = 0
        runtime.resources.uptime = { uptime }
        runtime.resources.observeMemoryPressure(true)
        uptime = 10
        runtime.resources.observeMemoryPressure(true)
        runtime.noteGenerationWatchdog(interruption)
        var done = false
        var showedUnload = false
        let window = NSWindow(contentRect: .init(x: 0, y: 0, width: 680, height: 600),
                              styleMask: [.titled, .closable], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.title = "Build227 isolated theme fixture — \(mode)"
        let interruption = interruption
        window.contentView = NSHostingView(rootView: VStack(alignment: .leading, spacing: 12) {
            Text("Settings").font(LLMiniType.title)
            AppThemeSettingsView(defaults: defaults)
            ModelResourceStatusView(runtime: runtime)
            HStack {
                Button("Show unload result") {
                    Task { @MainActor in
                        do {
                        runtime.resources.thermalSource = { .nominal }
                        runtime.resources.refreshThermalState()
                        runtime.resources.observeMemoryPressure(false)
                        let handle = try runtime.startRun(operation: { _ in
                            throw ToolExecutionError.generationWatchdogReached(interruption)
                        })
                        _ = try await runtime.wait(for: handle)
                        showedUnload = runtime.watchdogNotice == .unloaded
                        } catch { XCTFail("Theme fixture action failed: \(error)") }
                    }
                }
                Button("Finish fixture") { done = true }
            }
            Spacer()
        }.padding(16).frame(width: 680, height: 600).background(LLMiniUI.surfaceBase))
        window.center(); window.makeKeyAndOrderFront(nil); NSApplication.shared.activate()
        defer { window.close() }
        var choices: [String] = []
        let deadline = Date().addingTimeInterval(900)
        while !done, Date() < deadline {
            let choice = AppThemePolicy.chosen(defaults: defaults)
            if choices.last != choice.rawValue {
                choices.append(choice.rawValue)
                let appearance = window.effectiveAppearance.bestMatch(from: [.aqua, .darkAqua])
                if choice == .dark { XCTAssertEqual(appearance, .darkAqua) }
                if choice == .light { XCTAssertEqual(appearance, .aqua) }
                if choice == .system { XCTAssertNil(NSApplication.shared.appearance) }
            }
            try await Task.sleep(for: .milliseconds(100))
        }
        XCTAssertTrue(done, "Native fixture must be explicitly completed")
        XCTAssertTrue(showedUnload)
        if mode == "choose" {
            XCTAssertTrue(Set(["system", "light", "dark"]).isSubset(of: Set(choices)))
            XCTAssertGreaterThanOrEqual(choices.filter { $0 == "system" }.count, 2)
        }
        XCTAssertEqual(AppThemePolicy.chosen(defaults: defaults), .dark)
        XCTAssertTrue(defaults.synchronize())
        let receipt: [String: Any] = ["mode": mode, "choices": choices, "preferenceSuite": suite,
            "reopenedDark": mode == "reopen", "showedUnload": showedUnload,
            "finalAppearance": window.effectiveAppearance.name.rawValue,
            "locale": Bundle.main.preferredLocalizations.first ?? "unknown"]
        try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
            .write(to: evidence.appendingPathComponent("native-receipt.json"), options: .withoutOverwriting)
        retainForRestart = mode == "choose" && done && showedUnload
            && Set(["system", "light", "dark"]).isSubset(of: Set(choices))
            && (testRun?.failureCount ?? 0) == 0
        await runtime.engine.unload()
    }
}


extension ModelResourceTests {
    func testRepetitionDoesNotLatchResourceAdmissionOrUnloadModel() async throws {
        let runtime = runtime()
        for _ in 0..<3 {
            runtime.noteGenerationWatchdog(.repeatingReasoning(times: 8))
            try await runtime.waitForHeavyOperation()
        }
        XCTAssertEqual(runtime.consecutiveWatchdogInterruptions, 0)
        XCTAssertNil(runtime.watchdogNotice)
        XCTAssertTrue(runtime.engine.isModelLoaded)
        await runtime.engine.unload()
    }
}
