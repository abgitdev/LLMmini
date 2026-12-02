import AppKit
import Foundation
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

/// Opt-in observer of the real ContentView/Sidebar/PromptField workflow.
/// The operator chooses TextEdit, enters both requests and presses Return.
/// This harness never loads a model, grants app access, clicks, or calls send.
/// It does not close, save, or read TextEdit documents. Their visible outcome
/// requires separate native CUA evidence. Use an external 25-minute watchdog.
final class ComputerAppComposerAcceptanceTests: XCTestCase {
    private struct Failure: Error, CustomStringConvertible {
        let description: String
        init(_ description: String) { self.description = description }
    }

    @MainActor
    func testRealComposerLoadsSelectedQwenAcrossAutomaticIdleUnload() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_COMPUTER_COMPOSER_ACCEPTANCE"] == "1" else {
            throw XCTSkip("Explicit private native composer acceptance opt-in required")
        }
        guard environment["LLMINI_TEST_HOST"] == "1",
              environment["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let evidencePath = environment["LLMINI_COMPUTER_EVIDENCE_ROOT"],
              let modelPath = environment["LLMINI_COMPUTER_MODEL_PATH"],
              modelPath.hasPrefix("/") else {
            throw Failure("An exclusive isolated host, exact model path and owned evidence directory are required")
        }
        let evidence = try ownedEvidenceDirectory(evidencePath)
        let runID: UUID
        if let raw = environment["LLMINI_COMPUTER_COMPOSER_RUN_ID"] {
            guard let parsed = UUID(uuidString: raw) else { throw Failure("Invalid explicit composer run UUID") }
            runID = parsed
        } else { runID = UUID() }
        let basename = "computer-composer-\(runID.uuidString.lowercased())"
        let statusURL = evidence.appendingPathComponent("\(basename)-status.json")
        let receiptURL = evidence.appendingPathComponent("\(basename)-receipt.json")
        guard !FileManager.default.fileExists(atPath: statusURL.path),
              !FileManager.default.fileExists(atPath: receiptURL.path) else {
            throw Failure("Use a fresh run UUID; existing acceptance evidence will not be overwritten")
        }
        executionTimeAllowance = 1500
        try write(["phase": "preflight", "runID": runID.uuidString], to: statusURL, initial: true)
        print("[ComputerComposer] STATUS: \(statusURL.path)")
        print("[ComputerComposer] RECEIPT: \(receiptURL.path)")
        do {
            try await observeWorkflow(
                modelPath: modelPath, evidence: evidence, basename: basename,
                statusURL: statusURL, receiptURL: receiptURL
            )
        } catch {
            if !FileManager.default.fileExists(atPath: receiptURL.path) {
                try? write([
                    "kind": "real-ContentView-composer-local-Qwen-idle-reload",
                    "status": "failed", "failure": String(describing: error),
                    "cleanupJoined": false, "setupFailure": true,
                ], to: receiptURL, initial: true)
            }
            throw error
        }
    }

    @MainActor
    private func observeWorkflow(
        modelPath: String, evidence: URL, basename: String,
        statusURL: URL, receiptURL: URL
    ) async throws {
        let artifacts = evidence.appendingPathComponent("\(basename)-artifacts", isDirectory: true)
        try FileManager.default.createDirectory(at: artifacts, withIntermediateDirectories: false)
        let store = try ChatStore(unavailableReason: "Explicit isolated RAM-only composer acceptance")
        let thread = try store.createThread(mode: .temporary)
        thread.title = "Computer composer acceptance"
        thread.agentMode = false
        thread.projectContextEnabled = false
        thread.projectPath = nil
        thread.projectBookmarkData = nil
        thread.councilEnabled = false
        thread.agentInstructionsEnabled = false
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = false
        thread.kvCacheMode = .off
        thread.automaticLongTaskContinuation = false
        // Keep ordinary Thinking on and factory sampling. The real model
        // selection/load flow must work without hidden fixture normalization.
        thread.reasoningStrength = .medium
        thread.maxTokens = 1536
        guard let context = thread.modelContext,
              context.container.configurations.allSatisfy(\.isStoredInMemoryOnly) else {
            throw Failure("The real ContentView must receive only a RAM chat store")
        }
        try context.save()
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(),
                                         memoryStore: PersistentMemoryStore())
        let controller = ChatController()
        let startedAt = Date()
        var window: NSWindow?
        var failure: Error?
        var phase = "preflight"
        var transitions: [[String: Any]] = []
        var verifiedComputerRuns: [[String: Any]] = []
        var firstGrant: ComputerAppAccess?
        var firstRunID: UUID?
        var firstCompletedAt: Date?
        var idleUnloadedAt: Date?
        var firstStreamCount = 0
        var secondStreamCount = 0
        var sawFirstComposerLoad = false
        var sawSecondComposerLoad = false
        var observedIdleSeconds: TimeInterval?
        var library: ModelLibrary?

        func snapshot() -> [String: Any] {
            let grant = runtime.computerApps.access(for: thread.runtimeDescriptor)
            return [
                "phase": phase, "elapsedSeconds": Date().timeIntervalSince(startedAt),
                "modelLoaded": engine.isModelLoaded,
                "enginePhase": String(describing: engine.phase),
                "selectedModelID": library?.selectedModelID ?? "",
                "loadedModelID": engine.loadedModel?.id ?? "",
                "appBundleIdentifier": grant?.bundleIdentifier ?? "",
                "appGrantRevision": grant?.revision.uuidString ?? "",
                "draftBytes": library?.composerDraft(for: thread.id).text.utf8.count ?? 0,
                "isGenerating": controller.isGenerating(thread: thread),
                "isPreparingComposer": library?.isPreparingComposer(for: thread.id) ?? false,
                "generationStreamStarts": engine._generationStreamStartCountForTesting,
                "runStatuses": thread.runRecords.map { $0.status.rawValue },
                "pendingApprovalTitle": controller.pendingApproval?.title ?? "",
                "engineError": engine.errorMessage ?? "",
            ]
        }

        func publish(_ newPhase: String) throws {
            phase = newPhase
            let state = snapshot()
            transitions.append(state)
            try write(state, to: statusURL)
            print("[ComputerComposer] \(newPhase)")
        }

        do {
            let modelURL = URL(fileURLWithPath: modelPath).standardizedFileURL
            let inspection = try await engine._preflightPackageForTesting(at: modelURL)
            guard inspection.canonicalURL.lastPathComponent == "Qwen3.8-27B-4bit",
                  inspection.format == .mlxSafetensors, inspection.isLoadable,
                  inspection.capabilities.toolCalling == .declared,
                  inspection.capabilities.visionInput == .declared else {
                throw Failure("Only the exact preflighted local vision/tool-capable Qwen3.8-27B-4bit package is admitted")
            }
            let model = DiscoveredModel(inspection: inspection)
            let catalog = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(model: model))
            library = catalog
            await catalog.scan()
            guard catalog.models == [model], catalog.selectedModel?.id == model.id,
                  !engine.isModelLoaded, engine._generationStreamStartCountForTesting == 0,
                  runtime.computerApps.access(for: thread.runtimeDescriptor) == nil,
                  catalog.composerDraft(for: thread.id).text.isEmpty else {
                throw Failure("The starting fixture must have one model choice, no loaded model, grant, draft or generation")
            }
            let skillLibrary = AppSkillLibrary(rootURL: artifacts.appendingPathComponent("skills", isDirectory: true))
            let personaLibrary = AppPersonaLibrary(storageRootURL: artifacts.appendingPathComponent("personas", isDirectory: true),
                                                   mutationAllowed: { false })
            let content = ContentView(
                chatController: controller, applicationDelegate: ApplicationDelegate(),
                fixtureSelectedThreads: [thread], fixtureSidebarVisible: true,
                fixtureRunsIdleMonitor: true
            )
            .environment(runtime).environment(catalog).environment(store)
            .environment(skillLibrary).environment(personaLibrary)
            .environment(\.colorScheme, .dark)
            .frame(minWidth: AppWindowLayoutPolicy.minimumWidth, minHeight: AppWindowLayoutPolicy.minimumHeight)
            let nativeWindow = NSWindow(
                contentRect: NSRect(x: 70, y: 60, width: 1280, height: 850),
                styleMask: [.titled, .closable, .resizable, .fullSizeContentView],
                backing: .buffered, defer: false
            )
            nativeWindow.isReleasedWhenClosed = false
            nativeWindow.title = "LLMmini — real composer acceptance"
            nativeWindow.contentView = NSHostingView(rootView: content)
            window = nativeWindow
            nativeWindow.makeKeyAndOrderFront(nil)
            try publish("ready-first-send")
            print("[ComputerComposer] Use Computer → allow TextEdit, type the first request into Message, then press Return. No Folder or Agent setup. Do not use sidebar Load. After first completion wait for ready-second-send-after-idle before sending a second request.")
            let deadline = ContinuousClock.now.advanced(by: .seconds(1440))
            var lastHeartbeat = Date()
            while true {
                guard ContinuousClock.now < deadline else { throw Failure("Native composer acceptance exceeded 24 minutes; cleanup required") }
                guard nativeWindow.isVisible else { throw Failure("The acceptance window closed before both requests completed") }
                guard !thread.agentMode, !thread.projectContextEnabled,
                      thread.projectPath == nil, thread.projectBookmarkData == nil else {
                    throw Failure("Computer composer gained unexpected Folder/Agent workspace authority")
                }
                guard catalog.selectedModel?.id == model.id else { throw Failure("The explicit selected local model changed") }
                if let loaded = engine.loadedModel, loaded.id != model.id { throw Failure("Another model was loaded") }
                if let grant = runtime.computerApps.access(for: thread.runtimeDescriptor) {
                    guard grant.bundleIdentifier == "com.apple.TextEdit" else { throw Failure("The operator allowed an unexpected app") }
                    if let firstGrant {
                        guard grant == firstGrant else { throw Failure("The same app grant did not survive completion and idle unload") }
                    } else { firstGrant = grant }
                } else if firstGrant != nil { throw Failure("The explicit TextEdit grant was lost") }

                if engine.phase == .loading {
                    guard catalog.isPreparingComposer(for: thread.id) else {
                        throw Failure("Model loading was not initiated by the real composer Send")
                    }
                    guard firstGrant?.bundleIdentifier == "com.apple.TextEdit" else {
                        throw Failure("Allow TextEdit before starting the first composer load")
                    }
                    if firstRunID == nil, !sawFirstComposerLoad {
                        sawFirstComposerLoad = true
                        try publish("first-composer-loading")
                    } else if idleUnloadedAt != nil, !sawSecondComposerLoad {
                        sawSecondComposerLoad = true
                        try publish("second-composer-loading")
                    }
                }
                let records = thread.runRecords.sorted { $0.createdAt < $1.createdAt }
                guard records.count <= 2 else { throw Failure("More than the two declared native submissions were started") }
                if let stopped = records.first(where: {
                    [.failed, .cancelled, .pausedResumable, .pausedForContext, .pausedByUser, .interruptedByShutdown].contains($0.status)
                }) {
                    throw Failure("Native submission stopped as \(stopped.status.rawValue)")
                }
                let quiescent = !controller.isActive(thread: thread)
                    && runtime.runSupervisor.state == .idle && !runtime.runtimeOperationActive
                if quiescent, engine.phase != .loading,
                   !catalog.isPreparingComposer(for: thread.id),
                   records.count == (firstRunID == nil ? 0 : 1),
                   let error = engine.errorMessage, !error.isEmpty {
                    throw Failure("Composer model preparation failed before the expected run: \(error)")
                }
                if quiescent, engine.phase != .loading,
                   !catalog.isPreparingComposer(for: thread.id),
                   (sawFirstComposerLoad && firstRunID == nil && records.isEmpty
                    || sawSecondComposerLoad && records.count == 1) {
                    throw Failure("Composer preparation ended without sending its draft: \(engine.errorMessage ?? "cancelled or rejected")")
                }
                if firstRunID == nil, records.count == 1, records[0].status == .completed, quiescent {
                    guard sawFirstComposerLoad, firstGrant != nil, engine.isModelLoaded,
                          engine._generationStreamStartCountForTesting > 0 else { throw Failure("First completion lacked a real composer load or model generation") }
                    verifiedComputerRuns.append(try computerEvidence(for: records[0]))
                    firstRunID = records[0].id
                    firstCompletedAt = Date()
                    firstStreamCount = engine._generationStreamStartCountForTesting
                    try publish("first-complete-waiting-real-idle")
                }
                if firstRunID != nil, idleUnloadedAt == nil {
                    guard records.count == 1 else { throw Failure("Second Send occurred before observed automatic idle unload") }
                    if !engine.isModelLoaded, quiescent {
                        guard let automatic = runtime.lastAutomaticUnloadAt, let firstCompletedAt else {
                            throw Failure("The model unloaded without the production idle timer receipt")
                        }
                        let elapsed = Date().timeIntervalSince(firstCompletedAt)
                        guard elapsed >= TimeInterval(RuntimeCoordinator.modelIdleUnloadMinutes * 60) - 2 else {
                            throw Failure("The model unloaded before the real two-minute interval")
                        }
                        observedIdleSeconds = elapsed
                        idleUnloadedAt = automatic
                        try publish("ready-second-send-after-idle")
                    }
                }
                if idleUnloadedAt != nil, records.count == 2, records.allSatisfy({ $0.status == .completed }), quiescent {
                    secondStreamCount = engine._generationStreamStartCountForTesting
                    guard records[0].id == firstRunID, sawSecondComposerLoad,
                          secondStreamCount > firstStreamCount,
                          runtime.computerApps.access(for: thread.runtimeDescriptor) == firstGrant,
                          thread.sortedMessages.filter(\.isUser).count == 2,
                          catalog.composerDraft(for: thread.id).text.isEmpty else {
                        throw Failure("The second real Send did not reload, generate and consume exactly one draft with the original app grant")
                    }
                    verifiedComputerRuns.append(try computerEvidence(for: records[1]))
                    try publish("two-native-submissions-complete")
                    break
                }
                if Date().timeIntervalSince(lastHeartbeat) >= 5 {
                    try write(snapshot(), to: statusURL)
                    lastHeartbeat = Date()
                }
                try await Task.sleep(for: .milliseconds(200))
            }
        } catch { failure = error }

        var receipt: [String: Any] = [
            "kind": "real-ContentView-composer-local-Qwen-idle-reload",
            "status": failure == nil ? "passed" : "failed",
            "failure": failure.map(String.init(describing:)) ?? "",
            "hostPID": ProcessInfo.processInfo.processIdentifier,
            "build": Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "",
            "modelPath": modelPath, "elapsedSeconds": Date().timeIntervalSince(startedAt),
            "firstComposerLoadObserved": sawFirstComposerLoad,
            "secondComposerLoadObserved": sawSecondComposerLoad,
            "firstGenerationStreams": firstStreamCount, "finalGenerationStreams": secondStreamCount,
            "observedIdleSeconds": observedIdleSeconds ?? 0,
            "automaticUnloadDate": idleUnloadedAt?.description ?? "",
            "grantPreservedAcrossIdle": firstGrant != nil && runtime.computerApps.access(for: thread.runtimeDescriptor) == firstGrant,
            "runIDs": thread.runRecords.map { $0.id.uuidString },
            "runStatuses": thread.runRecords.map { $0.status.rawValue },
            "runErrors": thread.runRecords.compactMap(\.lastError),
            "verifiedComputerRuns": verifiedComputerRuns,
            "remainingDraft": library?.composerDraft(for: thread.id).text ?? "",
            "messages": thread.sortedMessages.map { ["role": $0.role, "content": $0.content, "toolName": $0.toolName ?? ""] },
            "transitions": transitions, "finalObservation": snapshot(),
            "lifecycleTrace": runtime.lifecycleTrace.map { String(describing: $0) },
            "nativeTextEditOutcomeRequiresSeparateCUAEvidence": true,
            "harnessNeverGrantedClickedLoadedOrSent": true,
        ]
        // Detach only our host, stopping its idle task before cleanup. Never
        // close or manipulate another app's windows or unsaved documents.
        if let window {
            for sheet in window.sheets { window.endSheet(sheet); sheet.orderOut(nil) }
            window.contentView = nil
            window.close()
        }
        await controller.stopAndWait(using: runtime)
        do { try await runtime.unload() } catch { failure = failure ?? error }
        let joined = !engine.isModelLoaded && runtime.runSupervisor.state == .idle
            && !controller.isActive(thread: thread) && controller.pendingApproval == nil
        if !joined { failure = failure ?? Failure("Cleanup did not join the model/controller") }
        receipt["cleanupJoined"] = joined
        receipt["modelUnloaded"] = !engine.isModelLoaded
        receipt["status"] = failure == nil ? "passed" : "failed"
        receipt["failure"] = failure.map(String.init(describing:)) ?? ""
        try write(receipt, to: receiptURL, initial: true)
        try write(["phase": "finished", "status": receipt["status"] ?? "failed", "receipt": receiptURL.path,
                   "cleanupJoined": joined], to: statusURL)
        if let failure { throw failure }
    }

    private struct Catalog: ModelCatalogScanning {
        let model: DiscoveredModel
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: [model]) }
    }

    @MainActor
    private func computerEvidence(for record: AgentRunRecord) throws -> [String: Any] {
        guard record.status == .completed, let state = record.runtimeState,
              state.toolCapabilityManifestStorage?.computerApp?.bundleIdentifier == "com.apple.TextEdit" else {
            throw Failure("A completed run lacks its frozen native TextEdit backend")
        }
        let history = state.toolHistory
        let successes = history.enumerated().filter {
            $0.element.succeeded && $0.element.error == nil
                && $0.element.providerWasInvokedStorage == true
        }
        let observations = successes.filter { $0.element.toolName == "get_app_state" }
        let mutations = successes.filter {
            ComputerAppBackend.toolNames.contains($0.element.toolName)
                && state.computerOperation(for: $0.element.toolName) == .mutation
        }
        guard let initialObservation = observations.first,
              let firstMutation = mutations.first,
              let lastMutation = mutations.last,
              initialObservation.offset < firstMutation.offset,
              let receipt = state.computerObservationReceiptStorage,
              receipt.call.name == "get_app_state",
              let result = receipt.result, result.succeeded, result.error == nil,
              result.providerWasInvokedStorage == true,
              result.callID == receipt.call.id,
              let finalObservation = observations.last,
              finalObservation.element.callID == result.callID,
              finalObservation.offset > lastMutation.offset,
              result.startedAt >= lastMutation.element.finishedAt,
              history.last(where: { ComputerAppBackend.toolNames.contains($0.toolName) })?.callID == result.callID else {
            throw Failure("Completed run lacks real get_app_state → successful native mutation → fresh final observation evidence")
        }
        return [
            "runID": record.id.uuidString,
            "successfulObservationCallIDs": observations.map { $0.element.callID.uuidString },
            "successfulMutationTools": mutations.map { $0.element.toolName },
            "successfulMutationCallIDs": mutations.map { $0.element.callID.uuidString },
            "finalFreshObservationCallID": result.callID.uuidString,
        ]
    }

    private func ownedEvidenceDirectory(_ path: String) throws -> URL {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().resolvingSymlinksInPath()
        let allowed = repository.appendingPathComponent(".local", isDirectory: true).pathComponents
        let url = URL(fileURLWithPath: path, isDirectory: true).standardizedFileURL
        guard path.hasPrefix("/"), url == url.resolvingSymlinksInPath(),
              url.pathComponents.count > allowed.count,
              Array(url.pathComponents.prefix(allowed.count)) == allowed,
              (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else {
            throw Failure("An existing non-symlink evidence directory under repository .local is required")
        }
        return url
    }

    private func write(_ value: [String: Any], to url: URL, initial: Bool = false) throws {
        let data = try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: url, options: initial ? .withoutOverwriting : .atomic)
    }
}
