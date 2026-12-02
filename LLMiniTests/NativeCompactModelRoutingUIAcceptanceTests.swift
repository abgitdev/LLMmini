import AppKit
import Darwin
import CryptoKit
import Foundation
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

#if DEBUG
/// Local-only compact-delta candidate. Declared saved choices/queue/drafts use
/// actual owners; only geometry is observed. No model streams or UI synthesis.
final class NativeCompactModelRoutingUIAcceptanceTests: XCTestCase {
    @MainActor
    func testNativeCompactRoutingGeometryWithoutLoading() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_COMPACT_ROUTING_UI_ACCEPTANCE"] == "1" else { throw XCTSkip("Explicit isolated routing UI opt-in required") }
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let path = env["LLMINI_COMPACT_ROUTING_UI_OUTPUT"], let nonce = env["LLMINI_COMPACT_ROUTING_UI_NONCE"],
              nonce.range(of: "^[a-f0-9]{32}$", options: .regularExpression) != nil,
              let sourceSHA = env["LLMINI_COMPACT_ROUTING_UI_SOURCE_SHA256"],
              sourceSHA == Self.sha(try Data(contentsOf: URL(fileURLWithPath: #filePath))) else {
            throw Failure("exclusive-current-source-and-nonce-required")
        }
        executionTimeAllowance = 820
        let harness = try Harness(output: Self.ownedOutput(path), nonce: nonce, sourceSHA: sourceSHA)
        var failure: Error?
        do { try await harness.run() } catch { failure = error }
        await harness.cleanup()
        try harness.finish(failure)
        if let failure { throw failure }
    }
    private struct Failure: Error, CustomStringConvertible {
        let description: String
        init(_ description: String) { self.description = description }
    }
    private struct Catalog: ModelCatalogScanning {
        let models: [DiscoveredModel]
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: models) }
    }
    private struct Stage {
        let number: Int, label: String, instructions: String
        let uiChecks: [String: Bool]
        var name: String { String(format: "%02d", number) + "-" + label }
    }
    @MainActor
    private final class Harness {
        let output: URL, fixture: URL
        let nonce: String, sourceSHA: String
        let store: ChatStore, left: ChatThread, right: ChatThread
        let skills: AppSkillLibrary, personas: AppPersonaLibrary
        let owners: DualModelRuntimeOwners, routing: ChatModelRouting, library: ModelLibrary
        let models: [DiscoveredModel], configHashes: [String: String]
        let identity: ComputerAppProcessIdentity, executableSHA: String
        let deadline = ContinuousClock.now.advanced(by: .seconds(780)), started = Date()
        let layoutRegistry = NativeFixtureLayoutRegistry()
        var window: NSWindow?, queue: QueuedTurn?
        var initialLeft: ChatModelChoice?, initialRight: ChatModelChoice?
        var seededLeft: ChatModelChoice?
        var geometryTimer: Timer?, traceHandle: FileHandle?
        var geometryFailure: String?, activeStage = "preparing"
        var geometryRevision = 0, traceBytes = 0
        var geometrySamples: [[String: Any]] = [], geometryHashes: [Int: String] = [:]
        var hostingRead: (() -> [String: Any])?
        var acceptedGeometry: [String: Any]?
        var results: [[String: Any]] = []
        var completed = false, joined = false
        var cleanupErrors: [String] = []
        var title: String { "LLMmini — compact routing UI \(nonce)" }
        var queueText: String { "Owned queued request \(nonce)" }
        var modelStreams: Int { owners.primary.runtime.engine._generationStreamStartCountForTesting + owners.secondary.runtime.engine._generationStreamStartCountForTesting }

        init(output: URL, nonce: String, sourceSHA: String) throws {
            self.output = output; self.nonce = nonce; self.sourceSHA = sourceSHA
            guard try FileManager.default.contentsOfDirectory(atPath: output.path).isEmpty else { throw Failure("fresh-empty-output-required") }
            fixture = output.appendingPathComponent("fixture-\(nonce)", isDirectory: true)
            try FileManager.default.createDirectory(at: fixture, withIntermediateDirectories: false)
            store = try ChatStore(localStoreURL: fixture.appendingPathComponent("Chats.store"))
            guard store.threads.isEmpty, store.persistenceError == nil else { throw Failure("fresh-owned-store-required") }
            // ChatStore orders newest first. Creation order
            // makes the A pane first without mutating selection after mounting.
            right = try store.createThread(mode: .local)
            left = try store.createThread(mode: .local)
            for (thread, label) in [(left, "Route A"), (right, "Route B")] {
                try store.updateChatSettings(thread, operation: "prepare routing UI fixture") {
                    $0.title = "\(label) \(nonce)"; $0.agentMode = false; $0.projectContextEnabled = false
                    $0.agentInstructionsEnabled = false; $0.userMemoryEnabled = false; $0.projectMemoryEnabled = false
                    $0.councilEnabled = false; $0.thinkingEnabled = false; $0.reasoningStrength = .none
                    $0.kvCacheMode = .off; $0.contextTokens = 0; $0.systemPrompt = "\(label) original \(nonce)"
                }
            }
            let metadataRoot = fixture
            let entries = try ["A", "B"].map { try Self.metadataModel($0, nonce: nonce, root: metadataRoot) }
            models = entries.map(\.0)
            configHashes = Dictionary(uniqueKeysWithValues: entries.map { ($0.1.path, $0.2) })
            for model in models { _ = try ManagedModelMemoryPlan.precheck(model: model) }
            library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(models: models))
            skills = AppSkillLibrary(rootURL: fixture.appendingPathComponent("skills"))
            personas = AppPersonaLibrary(storageRootURL: fixture.appendingPathComponent("personas"), mutationAllowed: { false })
            owners = try DualModelRuntimeOwners(store: store, appSkillLibrary: skills, appPersonaLibrary: personas,
                sharedMemoryStore: PersistentMemoryStore())
            routing = ChatModelRouting(owners: owners, store: store)
            routing.restoreRoutes(); routing.installControllerAdmission(library: library)
            guard owners.primary.runtime !== owners.secondary.runtime,
                  owners.primary.controller !== owners.secondary.controller,
                  owners.primary.runtime.structuredMemory === owners.secondary.runtime.structuredMemory else {
                throw Failure("actual-independent-owners-shared-memory-required")
            }
            let bundle = try XCTUnwrap(Bundle.main.bundleIdentifier)
            identity = try XCTUnwrap(ComputerAppProcessIdentity.live(bundleIdentifier: bundle, processID: ProcessInfo.processInfo.processIdentifier))
            let executable = try XCTUnwrap(Bundle.main.executableURL?.absoluteURL)
            guard executable.resolvingSymlinksInPath().path == identity.executablePath else { throw Failure("host-executable-mismatch") }
            executableSHA = NativeCompactModelRoutingUIAcceptanceTests.sha(try Data(contentsOf: executable))
        }

        static func metadataModel(_ label: String, nonce: String, root: URL) throws -> (DiscoveredModel, URL, String) {
            let directory = root.appendingPathComponent("metadata-model-\(label)", isDirectory: true)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
            let configuration: [String: Any] = ["model_type": "qwen3_5_text", "num_hidden_layers": 4,
                "hidden_size": 256, "intermediate_size": 1_024, "num_attention_heads": 4,
                "num_key_value_heads": 1, "head_dim": 64, "vocab_size": 32_768, "full_attention_interval": 4,
                "linear_num_value_heads": 4, "linear_num_key_heads": 4, "linear_key_head_dim": 64,
                "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"]]
            let data = try JSONSerialization.data(withJSONObject: configuration, options: [.sortedKeys])
            let file = directory.appendingPathComponent("config.json")
            try data.write(to: file, options: .withoutOverwriting)
            let model = DiscoveredModel(name: "UI metadata \(label) \(nonce)", inspection: .init(
                canonicalURL: directory, format: .mlxSafetensors, architecture: "qwen3_5_text", kind: .llm,
                capabilities: .init(), weightLayout: .single("model.safetensors"), sizeBytes: 1,
                incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
            // Deliberately no weight/tokenizer files: only the actual bounded
            // UI/profile precheck is exercised, never a native model package.
            return (model, file, NativeCompactModelRoutingUIAcceptanceTests.sha(data))
        }

        var stages: [Stage] { [
            .init(number: 1, label: "compact-dark-split", instructions: "This is a fresh declared fixture: two actual saved model choices, A's stale queue and both drafts are already seeded. Inspect the dark two-pane layout, both model badges/drafts, selectable queue text and its Model changed warning, and both model/task/send controls. Do not Load, Send, edit, delete or change a model. First inspect --check-stage geometry; if the owned window grew, preserve that evidence before ONE genuine manual native resize attempt to 700×640 content bounds. Do not keep resetting it. Wait for at least two seconds of stable compact geometry, capture and acknowledge only if controls remain reachable. If it cannot remain compact, report the measured failure without ACK.", uiChecks: ["twoPanesVisible": true, "distinctModelBadges": true, "bothDraftsPreserved": true, "staleQueueWarningVisible": true, "queueTextSelectable": true, "compactControlsReachable": true, "darkAppearanceVisible": true, "noOpenSheet": true]),
            .init(number: 2, label: "secondary-sheet", instructions: "Using the real sidebar, select Route B alone. Open its workspace menu → Conversation settings…. Verify the Chat Settings scope is Route B, with its original prompt. Leave the sheet open and capture it. Do not edit settings. The passive geometry trace records sheet and single-pane transitions; no repeated earlier model/memory workflows are needed.", uiChecks: ["secondarySettingsScopeVisible": true, "secondaryOriginalPromptVisible": true, "singleConversationBehindSheet": true]),
            .init(number: 3, label: "compact-light-restored", instructions: "Appearance is now light; the fixture has not resized the window again. Click Done. Select Route A alone, then open Route B's fresh context menu and choose Open alongside. Hide the sidebar overlay. First inspect live geometry and preserve any growth; if needed make ONE genuine manual native resize attempt to 700×640 content bounds, then leave it untouched for at least two seconds. Inspect both badges/drafts, A's visible selectable stale queue warning, both reachable composer/picker/task controls and no sheet. Capture/ACK only if it remains compact; otherwise report the exact min/fitting/window sizes and leave this row failed. Never Load or Send.", uiChecks: ["twoPanesVisible": true, "distinctModelBadges": true, "bothDraftsPreserved": true, "staleQueueWarningVisible": true, "queueTextSelectable": true, "compactControlsReachable": true, "lightAppearanceVisible": true, "noOpenSheet": true])
        ] }

        func run() async throws {
            await library.scan()
            guard library.models.map(\.id) == models.map(\.id), library.scanError == nil,
                  store.threads.map(\.id) == [left.id, right.id] else { throw Failure("declared-catalog-or-pane-order-mismatch") }
            // Declared setup through real persistence/router APIs, not fake UI.
            try routing.select(models[0], use: .concurrentText, for: left)
            try routing.select(models[1], use: .concurrentText, for: right)
            initialLeft = try XCTUnwrap(routing.choice(for: left))
            initialRight = try XCTUnwrap(routing.choice(for: right))
            let queuedChoice = try XCTUnwrap(initialLeft)
            let turn = try store.enqueue(prompt: queueText, images: [], videos: [], documents: [],
                scheduledFor: Date().addingTimeInterval(86_400), in: left)
            let session = try store.persistence.session(for: turn.modelContext, operation: "fixture queue route")
            try session.update(turn) {
                $0.modelChoiceRevision = queuedChoice.revision
                $0.modelIdentifier = queuedChoice.modelIdentifier
            }
            try session.save(operation: "fixture queue route"); queue = turn
            try routing.select(models[0], use: .concurrentText, for: left)
            seededLeft = try XCTUnwrap(routing.choice(for: left))
            try routing.beginComparison(library: library)
            library.composerDraft(for: left.id).text = "Draft A \(nonce)"
            library.composerDraft(for: right.id).text = "Draft B \(nonce)"
            let view = ContentView(chatController: owners.primary.controller, applicationDelegate: ApplicationDelegate(),
                fixtureSelectedThreads: [left, right], fixtureSidebarVisible: false, fixtureRunsIdleMonitor: false,
                fixtureLayoutRegistry: layoutRegistry)
                .environment(owners.primary.runtime).environment(library).environment(store).environment(skills).environment(personas)
                .environment(\.chatModelRouting, routing)
                .frame(minWidth: AppWindowLayoutPolicy.minimumWidth, minHeight: AppWindowLayoutPolicy.minimumHeight)
            let workAreas = NSScreen.screens.map(\.visibleFrame)
            guard let visible = workAreas.filter({ $0.width >= 740 && $0.height >= 680 })
                .max(by: { $0.width * $0.height < $1.width * $1.height }) else { throw Failure("owned-workarea-too-small-\(workAreas)") }
            // Sole programmatic size: no reset at/after sheet or split transitions.
            let host = NSWindow(contentRect: .init(x: visible.minX + 20, y: visible.minY + 20, width: 700, height: 640),
                styleMask: [.titled, .closable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
            host.isReleasedWhenClosed = false; host.title = title; host.appearance = NSAppearance(named: .darkAqua)
            let hosting = NSHostingView(rootView: view)
            hostingRead = { [weak hosting] in
                guard let hosting else { return [:] }
                return ["sizingOptions": hosting.sizingOptions.rawValue,
                    "intrinsic": Self.size(hosting.intrinsicContentSize), "fitting": Self.size(hosting.fittingSize)]
            }
            host.contentView = hosting; window = host
            try layoutRegistry.bind(content: hosting, window: host)
            let traceURL = output.appendingPathComponent("geometry-trace.jsonl")
            let fd = Darwin.open(traceURL.path, O_WRONLY | O_APPEND | O_CREAT | O_EXCL | O_NOFOLLOW, 0o600)
            guard fd >= 0 else { throw Failure("fresh-owned-geometry-trace-required") }
            traceHandle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
            host.makeKeyAndOrderFront(nil)
            geometryTimer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
                MainActor.assumeIsolated { self?.refreshGeometry() }
            }
            for stage in stages {
                try check(); activeStage = stage.name
                if stage.number == 3 { host.appearance = NSAppearance(named: .aqua) }
                refreshGeometry(); try check()
                let checkpoint = try publish(stage)
                let evidence = try await awaitEvidence(stage, checkpoint: checkpoint)
                refreshGeometry(); try check(); try verify(stage)
                results.append(["stage": stage.name, "status": "passed", "operatorEvidence": evidence,
                    "state": try stateJSON(), "geometry": acceptedGeometry ?? [:],
                    "declaredFixtureMutation": false, "injectedFailure": false])
            }
            completed = true
        }

        func verify(_ stage: Stage) throws {
            let a = try XCTUnwrap(routing.choice(for: left)), b = try XCTUnwrap(routing.choice(for: right))
            guard a == seededLeft, b == initialRight, a.revision != initialLeft?.revision,
                  a.modelIdentifier == models[0].id, b.modelIdentifier == models[1].id,
                  a.use == .concurrentText, b.use == .concurrentText, owners.isComparisonMode,
                  try routing.route(for: left, library: library).laneID == owners.primary.id,
                  try routing.route(for: right, library: library).laneID == owners.secondary.id,
                  let queue, queue.prompt == queueText, queue.thread === left, queue.admittedRunID == nil,
                  queue.modelChoiceRevision == initialLeft?.revision,
                  queue.modelIdentifier == initialLeft?.modelIdentifier, queue.needsModelChoiceReview,
                  !left.userMemoryEnabled, !right.userMemoryEnabled,
                  left.systemPrompt == "Route A original \(nonce)", right.systemPrompt == "Route B original \(nonce)" else {
                throw Failure("seeded-routes-queue-or-settings-changed")
            }
            let fresh = ModelContext(try XCTUnwrap(left.modelContext).container); fresh.autosaveEnabled = false
            let chats = try fresh.fetch(FetchDescriptor<ChatThread>())
            guard chats.count == 2 else { throw Failure("unexpected-durable-chat-count") }
            for original in [left, right] {
                let saved = try XCTUnwrap(chats.first(where: { $0.id == original.id }))
                guard saved.modelChoiceData == original.modelChoiceData, !saved.userMemoryEnabled,
                      saved.systemPrompt == original.systemPrompt else { throw Failure("route-settings-not-visible-in-fresh-context") }
            }
            let turns = try fresh.fetch(FetchDescriptor<QueuedTurn>())
            guard turns.count == 1, let saved = turns.first, saved.prompt == queue.prompt,
                  saved.modelChoiceRevision == queue.modelChoiceRevision, saved.modelIdentifier == queue.modelIdentifier,
                  saved.thread?.id == left.id, saved.admittedRunID == nil else { throw Failure("durable-queue-route-mismatch") }
            try verifyGeometry(stage)
        }

        static func size(_ value: NSSize) -> [Double] { [Double(value.width), Double(value.height)] }
        static func rect(_ value: NSRect) -> [Double] { [Double(value.minX), Double(value.minY), Double(value.width), Double(value.height)] }
        func geometry() throws -> [String: Any] {
            guard let window, let content = window.contentView, let hosting = hostingRead?(), !hosting.isEmpty else { throw Failure("owned-hosting-view-missing") }
            let splitSnapshot: OwnedCompactProbeGeometry.Snapshot
            do { splitSnapshot = try OwnedCompactProbeGeometry.read(registry: layoutRegistry, content: content,
                window: window, allowedThreads: [left.id, right.id]) }
            catch let failure as NativeFixtureLayoutRegistry.ObservationFailure {
                // Persist bounded actionable evidence before refreshGeometry
                // makes this observation failure terminal for the owned row.
                let evidence: [String: Any] = ["schemaVersion": 1, "status": "failed",
                    "nonce": nonce, "host": hostJSON, "stage": activeStage, "revision": geometryRevision,
                    "windowNumber": window.windowNumber, "windowTitle": title,
                    "windowFrame": Self.rect(window.frame), "contentBounds": Self.rect(content.bounds),
                    "observedAt": Date().timeIntervalSince1970, "observation": failure.diagnostics]
                do {
                    let bytes = try JSONSerialization.data(withJSONObject: evidence, options: [.sortedKeys])
                    guard bytes.count <= 16 * 1_024 else { throw Failure("bounded-geometry-failure-evidence-exceeded") }
                    try Self.publish(bytes, to: output.appendingPathComponent("geometry-failure.json"))
                } catch {
                    throw Failure("geometry-failure-evidence-write-failed: \(failure.reason); \(error)")
                }
                throw failure
            }
            return ["schemaVersion": 1, "status": "awaiting-operator", "stage": activeStage,
                "nonce": nonce, "host": hostJSON, "revision": geometryRevision,
                "windowNumber": window.windowNumber, "windowTitle": title,
                "windowFrame": Self.rect(window.frame), "contentBounds": Self.rect(content.bounds),
                "contentLayoutRect": Self.rect(window.contentLayoutRect), "minimumSize": Self.size(window.minSize),
                "contentMinimumSize": Self.size(window.contentMinSize), "hosting": hosting,
                "sheets": try ownedSheets().map { Self.rect($0.frame) }, "splits": splitSnapshot.splits,
                "splitObservation": splitSnapshot.diagnostics,
                "appearance": window.effectiveAppearance.bestMatch(from: [.aqua, .darkAqua])?.rawValue ?? "unknown",
                "monotonicSeconds": ProcessInfo.processInfo.systemUptime,
                "sampledAt": Date().timeIntervalSince1970, "expiresAt": Date().timeIntervalSince1970 + 2]
        }
        func refreshGeometry() {
            guard geometryFailure == nil, traceHandle != nil else { return }
            do {
                try check(); geometryRevision += 1
                guard geometryRevision <= 1_800 else { throw Failure("geometry-sample-bound-exceeded") }
                let row = try geometry()
                let data = try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys])
                guard data.count <= 16 * 1_024, traceBytes + data.count + 1 <= 4 * 1_024 * 1_024 else { throw Failure("geometry-byte-bound-exceeded") }
                var line = data; line.append(10); try traceHandle?.write(contentsOf: line); traceBytes += line.count
                geometrySamples.append(row); geometryHashes[geometryRevision] = NativeCompactModelRoutingUIAcceptanceTests.sha(data)
                try Self.publish(data, to: output.appendingPathComponent("geometry-live.json"))
            } catch { geometryFailure = String(describing: error) }
        }
        func compact(_ row: [String: Any]) -> Bool {
            guard let bounds = row["contentBounds"] as? [Double], bounds.count == 4,
                  abs(bounds[2] - 700) <= 1, abs(bounds[3] - 640) <= 1,
                  let observed = row["splitObservation"] as? [String: Any],
                  observed["state"] as? String == "split",
                  let candidates = observed["splitCandidates"] as? [[String: Any]], candidates.count == 1,
                  candidates[0]["accepted"] as? Bool == true,
                  let splits = row["splits"] as? [[String: Any]], splits.count == 1,
                  let frame = splits[0]["frame"] as? [Double], frame.count == 4,
                  abs(frame[0]) <= 1, abs(frame[2] - 700) <= 1,
                  let children = splits[0]["children"] as? [[Double]], children.count == 2,
                  children.allSatisfy({ $0.count == 4 && $0[2] >= 299 && $0[2] <= 401 }),
                  abs(children[0][0]) <= 1, abs(children[1][0] + children[1][2] - 700) <= 1,
                  let sheets = row["sheets"] as? [[Double]], sheets.isEmpty else { return false }
            return true
        }
        func observedSinglePane(_ row: [String: Any]) -> Bool {
            guard let observed = row["splitObservation"] as? [String: Any],
                  observed["state"] as? String == "single",
                  let single = observed["singlePane"] as? [String: Any],
                  let threadID = single["threadID"] as? String, [left.id.uuidString, right.id.uuidString].contains(threadID),
                  let candidates = observed["splitCandidates"] as? [[String: Any]], candidates.isEmpty,
                  let splits = row["splits"] as? [[String: Any]], splits.isEmpty else { return false }
            return true
        }
        func verifyGeometry(_ stage: Stage) throws {
            guard let acceptedGeometry, let time = acceptedGeometry["sampledAt"] as? Double,
                  Date().timeIntervalSince1970 - time <= 8 else { throw Failure("fresh-geometry-evidence-required") }
            let recent = geometrySamples.filter { $0["stage"] as? String == stage.name }
            if stage.number == 2 {
                guard let sheets = acceptedGeometry["sheets"] as? [[Double]], sheets.count == 1,
                      observedSinglePane(acceptedGeometry),
                      ((acceptedGeometry["splitObservation"] as? [String: Any])?["singlePane"] as? [String: Any])?["threadID"] as? String == right.id.uuidString,
                      let latest = recent.last, let liveSheets = latest["sheets"] as? [[Double]], liveSheets.count == 1,
                      observedSinglePane(latest) else { throw Failure("actual-single-pane-settings-sheet-required") }
                return
            }
            let acceptedRevision = try XCTUnwrap(acceptedGeometry["revision"] as? Int)
            let captured = recent.filter { ($0["revision"] as? Int ?? Int.max) <= acceptedRevision }
            let stable = Array(captured.reversed().prefix { compact($0) }.reversed())
            guard compact(acceptedGeometry), let latest = recent.last, compact(latest),
                  let first = stable.first?["monotonicSeconds"] as? Double,
                  let last = stable.last?["monotonicSeconds"] as? Double, last - first >= 2,
                  stable.last?["revision"] as? Int == acceptedRevision else {
                throw Failure("cannot-remain-700x640-compact-split; inspect geometry-trace.jsonl min/fitting/window values; no automatic resize or successful compact claim")
            }
            guard acceptedGeometry["appearance"] as? String == (stage.number == 1 ? NSAppearance.Name.darkAqua.rawValue : NSAppearance.Name.aqua.rawValue) else { throw Failure("actual-appearance-mismatch") }
            if stage.number == 3 {
                guard recent.contains(where: { (($0["sheets"] as? [[Double]])?.isEmpty == true) && observedSinglePane($0) }) else {
                    throw Failure("fresh-sheet-to-single-to-split-transition-not-observed")
                }
            }
        }

        func stateJSON() throws -> [String: Any] {
            func row(_ thread: ChatThread) throws -> [String: Any] {
                let choice = try routing.choice(for: thread)
                let route = try routing.route(for: thread, library: library)
                return ["chatID": thread.id.uuidString, "laneID": route.laneID.uuidString,
                    "modelID": choice?.modelIdentifier as Any? ?? NSNull(), "choiceRevision": choice?.revision.uuidString as Any? ?? NSNull(),
                    "personalMemory": thread.userMemoryEnabled, "systemPrompt": thread.systemPrompt]
            }
            return ["A": try row(left), "B": try row(right), "comparisonMode": owners.isComparisonMode,
                "queueNeedsReview": queue?.needsModelChoiceReview as Any? ?? NSNull(), "reservedBytes": owners.admission.reservedBytes]
        }
        func check() throws {
            try Task.checkCancellation()
            if let geometryFailure { throw Failure("geometry-observation-failed: \(geometryFailure)") }
            guard ContinuousClock.now < deadline, window?.isVisible == true, window?.title == title,
                  (window?.windowNumber ?? 0) > 0, output == output.resolvingSymlinksInPath(),
                  fixture == fixture.resolvingSymlinksInPath(),
                  ComputerAppProcessIdentity.live(bundleIdentifier: identity.bundleIdentifier, processID: identity.processID) == identity,
                  store.threads.count == 2, modelStreams == 0, owners.admission.reservedBytes == 0,
                  library.composerDraft(for: left.id).text == "Draft A \(nonce)",
                  library.composerDraft(for: right.id).text == "Draft B \(nonce)" else { throw Failure("owned-routing-ui-boundary-changed") }
            for lane in [owners.primary, owners.secondary] {
                guard lane.runtime.engine.isModelLifecycleFullyReleased, !lane.runtime.runtimeOperationActive,
                      !lane.runtime.engine.isModelLoaded, !lane.runtime.runSupervisor.hasActiveRun,
                      !lane.controller.isGenerating, lane.controller.pendingApproval == nil,
                      !lane.runtime.computerApps.isRunning else { throw Failure("native-model-or-run-entered") }
            }
            for thread in [left, right] {
                guard thread.messages.isEmpty, thread.runRecords.isEmpty, !thread.agentMode, !thread.councilEnabled,
                      !thread.projectContextEnabled, thread.projectPath == nil, thread.projectBookmarkData == nil else { throw Failure("unexpected-task-project-state") }
            }
            for (path, expected) in configHashes {
                let file = URL(fileURLWithPath: path)
                guard file == file.resolvingSymlinksInPath() else { throw Failure("symlink-metadata-fixture") }
                let snapshot = try BoundedFileReader.read(at: file, maximumBytes: 64 * 1_024)
                guard !snapshot.isTruncated,
                      NativeCompactModelRoutingUIAcceptanceTests.sha(snapshot.data) == expected,
                      try FileManager.default.contentsOfDirectory(atPath: file.deletingLastPathComponent().path) == ["config.json"] else {
                    throw Failure("declared-metadata-fixture-changed")
                }
            }
        }
        func publish(_ stage: Stage) throws -> (String, String, URL) {
            let challenge = UUID().uuidString.lowercased()
            let ack = output.appendingPathComponent("operator-\(stage.name).json")
            guard !FileManager.default.fileExists(atPath: ack.path) else { throw Failure("preseeded-operator-evidence") }
            let value: [String: Any] = ["status": "awaiting-operator", "kind": "native-compact-routing-ui-v1", "stage": stage.name,
                "nonce": nonce, "challenge": challenge, "publishedAt": Date().timeIntervalSince1970,
                "stageTimeoutSeconds": 210, "overallTimeoutSeconds": 780, "host": hostJSON,
                "windowTitle": title, "windowNumber": window?.windowNumber ?? -1,
                "windowFrame": window.map { [$0.frame.minX, $0.frame.minY, $0.frame.width, $0.frame.height] } ?? [],
                "visibleFrame": window?.screen.map { [$0.visibleFrame.minX, $0.visibleFrame.minY, $0.visibleFrame.width, $0.visibleFrame.height] } ?? [],
                "ownedSheetFrames": try ownedSheets().map { [$0.frame.minX, $0.frame.minY, $0.frame.width, $0.frame.height] },
                "sourceSHA256": sourceSHA, "executableSHA256": executableSHA,
                "instructions": stage.instructions, "operatorEvidencePath": ack.path,
                "leftThreadID": left.id.uuidString, "rightThreadID": right.id.uuidString,
                "requiredUIChecks": stage.uiChecks, "modelStreams": modelStreams,
                "stateBefore": try stateJSON(), "declaredMetadataOnly": true, "directProductionContentView": true]
            let data = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .prettyPrinted])
            try Self.publish(data, to: output.appendingPathComponent("checkpoint.json"))
            return (challenge, NativeCompactModelRoutingUIAcceptanceTests.sha(data), ack)
        }

        func awaitEvidence(_ stage: Stage, checkpoint: (String, String, URL)) async throws -> [String: Any] {
            let expires = ContinuousClock.now.advanced(by: .seconds(210))
            while !FileManager.default.fileExists(atPath: checkpoint.2.path) {
                try check(); guard ContinuousClock.now < expires else { throw Failure("operator-stage-timeout-\(stage.name); no compact acceptance; inspect retained geometry-trace.jsonl and min/fitting sizes") }
                try await Task.sleep(for: .milliseconds(100))
            }
            guard checkpoint.2.resolvingSymlinksInPath() == checkpoint.2 else { throw Failure("symlink-evidence") }
            let bytes = try BoundedFileReader.read(at: checkpoint.2, maximumBytes: 8 * 1_024)
            guard !bytes.isTruncated, let value = try JSONSerialization.jsonObject(with: bytes.data) as? [String: Any],
                  value["stage"] as? String == stage.name, value["nonce"] as? String == nonce,
                  value["challenge"] as? String == checkpoint.0, value["checkpointSHA256"] as? String == checkpoint.1,
                  value["uiObserved"] as? Bool == true, value["uiChecks"] as? [String: Bool] == stage.uiChecks,
                  let screenshotName = value["screenshotName"] as? String,
                  screenshotName == "\(stage.name).jpg", let screenshotSHA = value["screenshotSHA256"] as? String else {
                throw Failure("wrong-or-stale-operator-evidence")
            }
            let image = output.appendingPathComponent(screenshotName)
            guard image.resolvingSymlinksInPath() == image else { throw Failure("symlink-screenshot") }
            let imageBytes = try BoundedFileReader.read(at: image, maximumBytes: 8 * 1_024 * 1_024)
            guard !imageBytes.isTruncated, imageBytes.data.count > 1_024,
                  imageBytes.data.prefix(3) == Data([0xff, 0xd8, 0xff]),
                  NativeCompactModelRoutingUIAcceptanceTests.sha(imageBytes.data) == screenshotSHA else { throw Failure("genuine-current-jpeg-evidence-required") }
            guard let revision = value["geometryRevision"] as? Int,
                  let geometrySHA = value["geometrySHA256"] as? String,
                  geometryHashes[revision] == geometrySHA,
                  let sample = geometrySamples.first(where: { $0["revision"] as? Int == revision }),
                  sample["stage"] as? String == stage.name,
                  let sampledAt = sample["sampledAt"] as? Double,
                  (0...5).contains(Date().timeIntervalSince1970 - sampledAt),
                  let observedAt = value["observedAt"] as? Double,
                  (0...30).contains(Date().timeIntervalSince1970 - observedAt) else { throw Failure("fresh-owned-geometry-receipt-required") }
            acceptedGeometry = sample
            // File bytes/hash bind evidence; actual UI observation belongs to
            // the operator. No screenshot/ACK is manufactured by this harness.
            return value
        }

        func ownedSheets() throws -> [NSWindow] {
            guard let window else { return [] }
            var seen: Set<ObjectIdentifier> = [ObjectIdentifier(window)]
            var collected: [NSWindow] = []
            func visit(_ parent: NSWindow, depth: Int) throws {
                guard depth <= 4 else { throw Failure("owned-sheet-depth-exceeded") }
                for sheet in parent.sheets {
                    guard collected.count < 4, sheet.sheetParent === parent,
                          seen.insert(ObjectIdentifier(sheet)).inserted else { throw Failure("owned-sheet-chain-invalid") }
                    collected.append(sheet)
                    try visit(sheet, depth: depth + 1)
                }
            }
            try visit(window, depth: 0)
            return collected
        }

        var hostJSON: [String: Any] { ["pid": identity.processID, "startSeconds": identity.startSeconds,
            "startMicroseconds": identity.startMicroseconds, "executable": identity.executablePath,
            "bundleIdentifier": identity.bundleIdentifier] }
        func cleanup() async {
            geometryTimer?.invalidate(); geometryTimer = nil
            do { try traceHandle?.synchronize(); try traceHandle?.close() }
            catch { cleanupErrors.append("geometry trace: \(error)") }
            traceHandle = nil; hostingRead = nil
            layoutRegistry.close()
            do { try Self.publish(try JSONSerialization.data(withJSONObject: ["status": "closed", "nonce": nonce, "revision": geometryRevision, "stage": activeStage], options: [.sortedKeys]), to: output.appendingPathComponent("geometry-live.json")) }
            catch { cleanupErrors.append("geometry terminal: \(error)") }
            // Unmount owned presentation first; never remove live SQLite files.
            if let window {
                do { for sheet in try ownedSheets().reversed() { sheet.sheetParent?.endSheet(sheet); sheet.orderOut(nil) } }
                catch { cleanupErrors.append("sheets: \(error)") }
                window.contentView = nil; window.close()
            }
            do { try await owners.shutdown() } catch { cleanupErrors.append("owners: \(error)") }
            do { try store.shutdown() } catch { cleanupErrors.append("store: \(error)") }
            joined = cleanupErrors.isEmpty && owners.hasShutDown && modelStreams == 0 && (window == nil || window?.isVisible == false)
                && [owners.primary, owners.secondary].allSatisfy {
                    $0.runtime.engine.isModelLifecycleFullyReleased && !$0.runtime.runSupervisor.hasActiveRun
                        && !$0.controller.isGenerating && $0.controller.pendingApproval == nil
                }
        }
        func finish(_ failure: Error?) throws {
            let passed = failure == nil && completed && joined && results.count == stages.count
            let value: [String: Any] = ["kind": "native-compact-routing-ui-v1", "status": passed ? "passed" : "failed",
                "failure": failure.map { String(describing: $0) } ?? "", "nonce": nonce, "host": hostJSON,
                "sourceSHA256": sourceSHA, "executableSHA256": executableSHA, "stages": results,
                "cleanupJoined": joined, "cleanupErrors": cleanupErrors, "modelStreams": modelStreams,
                "productionStoreOpened": false, "ownerWindowsClosed": false, "directProductionContentView": true,
                "actualDualOwners": true, "declaredMetadataOnly": true, "queueMonitorsExercised": false,
                "configHashes": configHashes, "seededState": "declared-actual-router-choices-stale-queue-drafts",
                "geometrySamples": geometrySamples.count, "geometryBytes": traceBytes, "geometryFailure": geometryFailure as Any? ?? NSNull(),
                "elapsedSeconds": Date().timeIntervalSince(started)]
            try Self.publishNew(try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .prettyPrinted]),
                to: output.appendingPathComponent("result.json"))
            try Self.publish(try JSONSerialization.data(withJSONObject: ["status": passed ? "passed" : "failed", "stage": "finished", "nonce": nonce]),
                to: output.appendingPathComponent("checkpoint.json"))
            guard passed else { throw Failure("native-model-routing-ui-acceptance-failed") }
        }
        static func publish(_ data: Data, to destination: URL) throws {
            if FileManager.default.fileExists(atPath: destination.path) { try data.write(to: destination, options: .atomic); return }
            try publishNew(data, to: destination)
        }
        static func publishNew(_ data: Data, to destination: URL) throws {
            let temporary = destination.deletingLastPathComponent().appendingPathComponent(".checkpoint-\(UUID()).tmp")
            try data.write(to: temporary, options: .withoutOverwriting)
            defer { try? FileManager.default.removeItem(at: temporary) }
            try FileManager.default.linkItem(at: temporary, to: destination)
        }
    }

    private static func sha(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }
    private static func ownedOutput(_ raw: String) throws -> URL {
        let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().resolvingSymlinksInPath()
        let directory = URL(fileURLWithPath: raw, isDirectory: true).standardizedFileURL
        let allowed = repo.appendingPathComponent(".local/verification/2026-09-08/continuation192")
        guard raw.hasPrefix("/"), directory == directory.resolvingSymlinksInPath(),
              directory.path.hasPrefix(allowed.path + "/item11-compact-routing-ui"), directory.lastPathComponent == "harness-output",
              directory.deletingLastPathComponent().lastPathComponent.range(of: "^item11-compact-routing-ui[1-9][0-9]*$", options: .regularExpression) != nil,
              directory.deletingLastPathComponent().deletingLastPathComponent().path == allowed.path,
              (try? directory.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else { throw Failure("owned-fresh-routing-ui-output-required") }
        return directory
    }
}

// The active native gate uses only fixture-injected background NSViews. The
// older AX helper below remains solely for its retained unit regressions.
@MainActor
private enum OwnedCompactProbeGeometry {
    struct Snapshot { let splits: [[String: Any]]; let diagnostics: [String: Any] }
    static let source = "owned-SwiftUI-background-NSView"
    static func rect(_ frame: NSRect) -> [Double] {
        [Double(frame.minX), Double(frame.minY), Double(frame.width), Double(frame.height)]
    }
    static func finite(_ frame: NSRect) -> Bool {
        [frame.origin.x, frame.origin.y, frame.width, frame.height].allSatisfy { $0.isFinite && abs($0) < 100_000 }
            && frame.width > 0 && frame.height > 0
    }
    static func contains(_ outer: NSRect, _ inner: NSRect) -> Bool {
        finite(outer) && finite(inner) && inner.minX >= outer.minX - 1 && inner.maxX <= outer.maxX + 1
            && inner.minY >= outer.minY - 1 && inner.maxY <= outer.maxY + 1
    }
    static func read(registry: NativeFixtureLayoutRegistry, content: NSView, window: NSWindow,
                     allowedThreads: Set<UUID>) throws -> Snapshot {
        let snapshot = try registry.snapshot(content: content, window: window)
        let values = snapshot.measurements
        var diagnostics: [String: Any] = ["kind": source, "registeredProbeCount": snapshot.registeredCount,
            "measuredProbeCount": values.count, "unavailable": snapshot.unavailable,
            "state": "pending", "splitCandidates": [] as [[String: Any]],
            "probes": values.map { value -> [String: Any] in
                ["token": value.token.uuidString, "role": value.tag.role.rawValue,
                 "layoutThreads": value.tag.threads.map(\.uuidString),
                 "threadID": value.tag.thread?.uuidString as Any? ?? NSNull(),
                 "frame": finite(value.frame) ? rect(value.frame) as Any : NSNull()]
            }]
        guard snapshot.unavailable.isEmpty, snapshot.registeredCount == values.count else {
            diagnostics["state"] = "refused"; return .init(splits: [], diagnostics: diagnostics)
        }
        if values.count == 1, let only = values.first, let thread = only.tag.thread,
           only.tag == .single(thread), allowedThreads.contains(thread), contains(content.bounds, only.frame) {
            diagnostics["state"] = "single"
            diagnostics["singlePane"] = ["threadID": thread.uuidString, "frame": rect(only.frame)]
            return .init(splits: [], diagnostics: diagnostics)
        }
        let containers = values.filter { $0.tag.role == .split }
        guard values.count == 3, containers.count == 1, let container = containers.first else {
            if !values.isEmpty { diagnostics["state"] = "refused" }
            return .init(splits: [], diagnostics: diagnostics)
        }
        let threads = container.tag.threads
        let panes = values.filter { $0.tag.role == .pane }.sorted { $0.frame.minX < $1.frame.minX }
        guard threads.count == 2, Set(threads).count == 2, Set(threads) == allowedThreads,
              container.tag == .split(threads), panes.count == 2,
              panes[0].tag == .pane(threads[0], in: threads), panes[1].tag == .pane(threads[1], in: threads) else {
            diagnostics["state"] = "refused"; return .init(splits: [], diagnostics: diagnostics)
        }
        let frame = container.frame, left = panes[0].frame, right = panes[1].frame
        let gap = right.minX - left.maxX
        let accepted = contains(content.bounds, frame) && contains(frame, left) && contains(frame, right)
            && (0...16).contains(gap)
            && abs(left.minX - frame.minX) <= 1 && abs(right.maxX - frame.maxX) <= 1
            && abs(left.minY - frame.minY) <= 1 && abs(right.minY - frame.minY) <= 1
            && abs(left.height - frame.height) <= 1 && abs(right.height - frame.height) <= 1
        diagnostics["splitCandidates"] = [["source": source, "layoutThreads": threads.map(\.uuidString), "accepted": accepted]]
        diagnostics["state"] = accepted ? "split" : "refused"
        guard accepted else { return .init(splits: [], diagnostics: diagnostics) }
        // This gap is derived from two measured pane edges, not a measurement
        // of an AX splitter or a claimed NSSplitView/divider object.
        return .init(splits: [["frame": rect(frame), "children": [rect(left), rect(right)],
            "dividerThickness": Double(gap), "observationSource": source,
            "gapSource": "difference-of-measured-pane-edges", "layoutThreads": threads.map(\.uuidString)]], diagnostics: diagnostics)
    }
}

// Retained historical AX unit helper; no longer called by the native gate.
// Test-only observer. The owning harness calls this synchronously on MainActor.
// AppKit's in-process accessibility objects are read only; no AXUIElement,
// application-wide lookup, setters, actions, hit tests or layout mutation.
@MainActor
private enum OwnedCompactSplitGeometry {
    struct Part {
        let role: NSAccessibility.Role?
        let frame: NSRect
    }
    struct Snapshot {
        var splits: [[String: Any]]
        var diagnostics: [String: Any]
    }
    struct ObservationFailure: Error { let reason: String; let diagnostics: [String: any Sendable] }

    static func rect(_ value: NSRect) -> [Double] {
        [Double(value.minX), Double(value.minY), Double(value.width), Double(value.height)]
    }
    static func finite(_ frame: NSRect) -> Bool {
        [frame.origin.x, frame.origin.y, frame.width, frame.height].allSatisfy {
            $0.isFinite && abs($0) < 100_000
        } && frame.width >= 0 && frame.height > 0
    }

    // Only a real split group's three immediate accessible children are used.
    // Frames are already converted from screen coordinates into content space.
    // Never synthesize panes by bisecting a container or using the divider value.
    static func candidate(frame: NSRect, parts: [Part]) -> [String: Any]? {
        guard finite(frame), frame.width > 0, parts.count == 3,
              parts.allSatisfy({ finite($0.frame) }) else { return nil }
        let dividers = parts.filter { $0.role == .splitter }
        let panes = parts.filter { $0.role == .group || $0.role == .layoutItem }
            .sorted { $0.frame.minX < $1.frame.minX }
        guard dividers.count == 1, panes.count == 2 else { return nil }
        let left = panes[0].frame, right = panes[1].frame, divider = dividers[0].frame
        let gap = right.minX - left.maxX
        guard left.width > 0, right.width > 0, (0...16).contains(gap),
              (0...16).contains(divider.width),
              abs(left.minX - frame.minX) <= 1, abs(right.maxX - frame.maxX) <= 1,
              abs(left.minY - frame.minY) <= 1, abs(right.minY - frame.minY) <= 1,
              abs(left.height - frame.height) <= 1, abs(right.height - frame.height) <= 1,
              divider.minX >= left.maxX - 1, divider.maxX <= right.minX + 1,
              abs(divider.minY - frame.minY) <= 1,
              abs(divider.height - frame.height) <= 1 else { return nil }
        return ["frame": rect(frame), "children": [rect(left), rect(right)],
            "dividerThickness": Double(gap), "dividerFrame": rect(divider),
            "observationSource": "owned-in-process-NSAccessibility",
            "role": NSAccessibility.Role.splitGroup.rawValue]
    }

    struct AccessFailure: Error {
        let reason: String
        let path: [Int]
        let nodeType: String
        let field: String
        let valueType: String
        let attributes: [String]
    }

    // Public NSObject informal accessibility getters remain available in AppKit.
    // A SwiftUI proxy need not adopt the entire modern @required protocol.
    @MainActor
    struct Element {
        let object: AnyObject
        let modern: (any NSAccessibilityProtocol)?
        let informal: NSObject?
        let attributes: [NSAccessibility.Attribute]
        let path: [Int]

        static func typeName(_ value: Any) -> String {
            String(String(reflecting: type(of: value)).prefix(128))
        }
        init(_ value: Any, path: [Int]) throws {
            self.path = path
            guard path.count <= 64 else {
                throw AccessFailure(reason: "bounded-owned-accessibility-tree-exceeded", path: Array(path.prefix(65)),
                    nodeType: Self.typeName(value), field: "children", valueType: Self.typeName(value), attributes: [])
            }
            if let modern = value as? any NSAccessibilityProtocol {
                object = modern as AnyObject; self.modern = modern
                informal = nil; attributes = []
            } else if let informal = value as? NSObject {
                object = informal; modern = nil; self.informal = informal
                let names = informal.accessibilityAttributeNames()
                guard names.count <= 256 else {
                    throw AccessFailure(reason: "bounded-informal-attributes-exceeded", path: path,
                        nodeType: Self.typeName(value), field: "attributeNames", valueType: "Array",
                        attributes: names.prefix(32).map { String($0.rawValue.prefix(64)) })
                }
                attributes = names
            } else {
                throw AccessFailure(reason: "unsupported-owned-accessibility-element", path: path,
                    nodeType: Self.typeName(value), field: "element", valueType: Self.typeName(value), attributes: [])
            }
        }
        func failure(_ reason: String, field: String, value: Any? = nil) -> AccessFailure {
            AccessFailure(reason: reason, path: path, nodeType: Self.typeName(object), field: field,
                valueType: value.map(Self.typeName) ?? "nil",
                attributes: attributes.prefix(32).map { String($0.rawValue.prefix(64)) })
        }
        func attribute(_ name: NSAccessibility.Attribute, required: Bool = false) throws -> Any? {
            guard let informal else { throw failure("invalid-informal-getter-route", field: name.rawValue) }
            guard attributes.contains(name) else {
                if required { throw failure("required-informal-attribute-not-advertised", field: name.rawValue) }
                return nil
            }
            let value = informal.accessibilityAttributeValue(name)
            if required, value == nil { throw failure("required-informal-attribute-missing", field: name.rawValue) }
            return value
        }
        func window() throws -> Any? {
            if let modern { return modern.accessibilityWindow() }
            return try attribute(.window)
        }
        func hidden() throws -> Bool {
            if let view = object as? NSView, view.isHiddenOrHasHiddenAncestor { return true }
            if let modern { return modern.isAccessibilityHidden() }
            // AXHidden is optional in the informal interface. Do not request an
            // unadvertised application-only attribute from a virtual element.
            guard let value = try attribute(.hidden) else { return false }
            guard let number = value as? NSNumber else { throw failure("invalid-informal-hidden-type", field: "AXHidden", value: value) }
            return number.boolValue
        }
        func role() throws -> NSAccessibility.Role? {
            if let modern { return modern.accessibilityRole() }
            let value = try attribute(.role, required: true)
            if let role = value as? NSAccessibility.Role { return role }
            guard let raw = value as? String, !raw.isEmpty, raw.utf8.count <= 128 else {
                throw failure("invalid-informal-role-type", field: "AXRole", value: value)
            }
            return NSAccessibility.Role(rawValue: raw)
        }
        func children() throws -> [Any] {
            if let modern { return modern.accessibilityChildren() ?? [] }
            guard let value = try attribute(.children) else { return [] }
            guard let children = value as? [Any] else {
                throw failure("invalid-informal-children-type", field: "AXChildren", value: value)
            }
            return children
        }
        func screenFrame() throws -> NSRect {
            if let modern { return modern.accessibilityFrame() }
            let rawPoint = try attribute(.position, required: true)
            let rawSize = try attribute(.size, required: true)
            guard let point = rawPoint as? NSValue,
                  String(cString: point.objCType) == String(cString: NSValue(point: .zero).objCType) else {
                throw failure("invalid-informal-point-encoding", field: "AXPosition", value: rawPoint)
            }
            guard let size = rawSize as? NSValue,
                  String(cString: size.objCType) == String(cString: NSValue(size: .zero).objCType) else {
                throw failure("invalid-informal-size-encoding", field: "AXSize", value: rawSize)
            }
            // AppKit's informal AXPosition is LOWER-left in screen coordinates.
            // Do not apply the external AXUIElement top-left coordinate rule.
            return NSRect(origin: point.pointValue, size: size.sizeValue)
        }
    }

    // Pure fake-object tests use this same traversal with an NSObject window
    // identity and identity conversion.
    static func observe(root: Any, expectedWindow: NSObject,
                        convertScreenFrame: (NSRect) -> NSRect) throws -> Snapshot {
        var visited = Set<ObjectIdentifier>(), retained: [AnyObject] = []
        var splits: [[String: Any]] = []
        var candidates: [[String: any Sendable]] = []
        var roles: [String] = []
        var modernCount = 0, informalCount = 0
        func belongs(_ element: Element) throws -> Bool {
            guard let declared = try element.window() else { return true }
            return (declared as AnyObject) === expectedWindow
        }
        func localFrame(_ element: Element) throws -> NSRect {
            convertScreenFrame(try element.screenFrame())
        }
        func walk(_ value: Any, path: [Int]) throws {
            guard visited.count < 2_000 else {
                throw AccessFailure(reason: "bounded-owned-accessibility-tree-exceeded", path: Array(path.prefix(65)),
                    nodeType: Element.typeName(value), field: "children", valueType: Element.typeName(value), attributes: [])
            }
            let element = try Element(value, path: path)
            guard visited.insert(ObjectIdentifier(element.object)).inserted else {
                throw element.failure("cyclic-or-duplicate-accessibility-tree", field: "children")
            }
            retained.append(element.object)
            if element.modern != nil { modernCount += 1 } else { informalCount += 1 }
            // Do not read a foreign declared window's role, children or frame.
            guard try belongs(element), try !element.hidden() else { return }
            let role = try element.role()
            if roles.count < 24 { roles.append(String((role?.rawValue ?? "nil").prefix(64))) }
            let children = try element.children()
            guard children.count <= 2_000 - visited.count else {
                throw element.failure("bounded-owned-accessibility-children-exceeded", field: "AXChildren")
            }
            if role == .splitGroup {
                guard candidates.count < 4 else { throw element.failure("unexpected-native-split-count", field: "AXRole") }
                var parts: [Part] = []
                for (index, child) in children.enumerated() {
                    let item = try Element(child, path: path + [index])
                    guard try belongs(item), try !item.hidden() else { continue }
                    let childRole = try item.role()
                    guard childRole == .group || childRole == .layoutItem || childRole == .splitter else {
                        throw item.failure("unsupported-split-child-role", field: "AXRole")
                    }
                    parts.append(Part(role: childRole, frame: try localFrame(item)))
                }
                let frame = try localFrame(element)
                let accepted = candidate(frame: frame, parts: parts)
                let childDiagnostics: [[String: any Sendable]] = parts.prefix(8).map {
                    ["role": $0.role?.rawValue ?? "nil", "frame": finite($0.frame) ? rect($0.frame) : []]
                }
                candidates.append(["role": role?.rawValue ?? "nil", "accepted": accepted != nil,
                    "frame": finite(frame) ? rect(frame) : [], "childCount": children.count,
                    "children": childDiagnostics])
                if let accepted { splits.append(accepted) }
            }
            for (index, child) in children.enumerated() { try walk(child, path: path + [index]) }
        }
        do { try walk(root, path: []) }
        catch let failure as AccessFailure {
            // Only bounded type/attribute names and child indices, never labels,
            // values or arbitrary object descriptions from the accessibility tree.
            throw ObservationFailure(reason: failure.reason, diagnostics: [
                "kind": "owned-in-process-NSAccessibility", "reason": failure.reason,
                "path": failure.path, "nodeType": failure.nodeType, "field": failure.field,
                "valueType": failure.valueType, "advertisedAttributes": failure.attributes,
                "visitedNodeCount": visited.count, "modernNodeCount": modernCount,
                "informalNodeCount": informalCount, "firstRoles": roles, "splitCandidates": candidates])
        }
        if candidates.count != splits.count { splits = [] }
        withExtendedLifetime(retained) {}
        return Snapshot(splits: splits, diagnostics: ["kind": "owned-in-process-NSAccessibility",
            "visitedNodeCount": visited.count, "modernNodeCount": modernCount,
            "informalNodeCount": informalCount, "firstRoles": roles, "splitCandidates": candidates])
    }
}

@MainActor
final class OwnedCompactSplitGeometryTests: XCTestCase {
    private typealias Part = OwnedCompactSplitGeometry.Part
    private let frame = NSRect(x: 0, y: 44, width: 700, height: 596)
    private var parts: [Part] {
        [.init(role: .group, frame: NSRect(x: 0, y: 44, width: 349.5, height: 596)),
         .init(role: .splitter, frame: NSRect(x: 349.5, y: 44, width: 1, height: 596)),
         .init(role: .group, frame: NSRect(x: 350.5, y: 44, width: 349.5, height: 596))]
    }
    func testObservedContainerDividerContainerShapeUsesActualFrames() throws {
        let result = try XCTUnwrap(OwnedCompactSplitGeometry.candidate(frame: frame, parts: parts))
        XCTAssertEqual(result["children"] as? [[Double]], [[0, 44, 349.5, 596], [350.5, 44, 349.5, 596]])
        XCTAssertEqual(result["dividerThickness"] as? Double, 1)
    }
    func testChildEnumerationOrderDoesNotChangePhysicalLeftRight() throws {
        let result = try XCTUnwrap(OwnedCompactSplitGeometry.candidate(frame: frame, parts: Array(parts.reversed())))
        XCTAssertEqual(result["children"] as? [[Double]], [[0, 44, 349.5, 596], [350.5, 44, 349.5, 596]])
    }
    func testMissingDividerAndAdditionalChildrenRefuse() {
        XCTAssertNil(OwnedCompactSplitGeometry.candidate(frame: frame, parts: [parts[0], parts[2]]))
        XCTAssertNil(OwnedCompactSplitGeometry.candidate(frame: frame, parts: parts + [parts[0]]))
    }
    func testArbitraryControlsCannotStandInForActualPaneContainers() {
        var value = parts
        value[0] = .init(role: .button, frame: parts[0].frame)
        XCTAssertNil(OwnedCompactSplitGeometry.candidate(frame: frame, parts: value))
    }
    func testOverlappingOrClippedPaneFramesRefuse() {
        var value = parts
        value[2] = .init(role: .group, frame: NSRect(x: 340, y: 44, width: 360, height: 596))
        XCTAssertNil(OwnedCompactSplitGeometry.candidate(frame: frame, parts: value))
        value[2] = .init(role: .group, frame: NSRect(x: 350.5, y: 44, width: 330, height: 596))
        XCTAssertNil(OwnedCompactSplitGeometry.candidate(frame: frame, parts: value))
    }
    func testDividerElsewhereOrHorizontalArrangementRefuses() {
        var value = parts
        value[1] = .init(role: .splitter, frame: NSRect(x: 200, y: 44, width: 1, height: 596))
        XCTAssertNil(OwnedCompactSplitGeometry.candidate(frame: frame, parts: value))
        value = [.init(role: .group, frame: NSRect(x: 0, y: 44, width: 700, height: 297.5)),
                 .init(role: .splitter, frame: NSRect(x: 0, y: 341.5, width: 700, height: 1)),
                 .init(role: .group, frame: NSRect(x: 0, y: 342.5, width: 700, height: 297.5))]
        XCTAssertNil(OwnedCompactSplitGeometry.candidate(frame: frame, parts: value))
    }
    func testNonfiniteAndEmptyFramesRefuse() {
        XCTAssertNil(OwnedCompactSplitGeometry.candidate(frame: NSRect(x: CGFloat.nan, y: 0, width: 700, height: 640), parts: parts))
        XCTAssertNil(OwnedCompactSplitGeometry.candidate(frame: .zero, parts: parts))
    }
    func testWideGeometryRemainsMeasuredWithoutClaimingCompact() throws {
        let large = NSRect(x: 0, y: 44, width: 1_100, height: 596)
        let children: [Part] = [.init(role: .group, frame: NSRect(x: 0, y: 44, width: 549.5, height: 596)),
            .init(role: .splitter, frame: NSRect(x: 549.5, y: 44, width: 1, height: 596)),
            .init(role: .group, frame: NSRect(x: 550.5, y: 44, width: 549.5, height: 596))]
        let result = try XCTUnwrap(OwnedCompactSplitGeometry.candidate(frame: large, parts: children))
        XCTAssertEqual((result["frame"] as? [Double])?[2], 1_100)
        // Existing harness/runner compact predicates still require 700 and 299...401.
    }
}

@MainActor
final class OwnedInformalCompactGeometryTests: XCTestCase {
    // These immutable/fake attributes use NSObject's documented public
    // overrides. No NSWindow, NSView, live AX tree or application is created.
    private final class Informal: NSObject {
        var values: [NSAccessibility.Attribute: Any]
        var reads: [NSAccessibility.Attribute] = []
        var advertised: [NSAccessibility.Attribute]?
        init(_ role: NSAccessibility.Role, frame: NSRect? = nil, children: [Any] = [], window: NSObject? = nil) {
            values = [.role: role.rawValue, .children: children]
            if let frame {
                values[.position] = NSValue(point: frame.origin); values[.size] = NSValue(size: frame.size)
            }
            if let window { values[.window] = window }
            super.init()
        }
        override func accessibilityAttributeNames() -> [NSAccessibility.Attribute] {
            advertised ?? Array(values.keys)
        }
        override func accessibilityAttributeValue(_ attribute: NSAccessibility.Attribute) -> Any? {
            reads.append(attribute); return values[attribute]
        }
    }
    private let frame = NSRect(x: 100, y: 144, width: 700, height: 596)
    private func tree(window: NSObject) -> (Informal, Informal, Informal) {
        let left = Informal(.group, frame: NSRect(x: 100, y: 144, width: 349.5, height: 596))
        let divider = Informal(.splitter, frame: NSRect(x: 449.5, y: 144, width: 1, height: 596))
        let right = Informal(.group, frame: NSRect(x: 450.5, y: 144, width: 349.5, height: 596))
        let split = Informal(.splitGroup, frame: frame, children: [left, divider, right], window: window)
        return (Informal(.group, children: [split], window: window), split, left)
    }
    private func observe(_ value: Any, window: NSObject) throws -> OwnedCompactSplitGeometry.Snapshot {
        try OwnedCompactSplitGeometry.observe(root: value, expectedWindow: window) {
            NSRect(x: $0.minX - 100, y: $0.minY - 100, width: $0.width, height: $0.height)
        }
    }
    func testInformalNSObjectWithoutFullProtocolUsesRealAdvertisedFrames() throws {
        let window = NSObject(), (root, _, left) = tree(window: window)
        XCTAssertFalse((root as AnyObject) is any NSAccessibilityProtocol)
        let value = try observe(root, window: window)
        XCTAssertEqual(value.splits.count, 1)
        XCTAssertEqual(value.splits[0]["frame"] as? [Double], [0, 44, 700, 596])
        XCTAssertEqual(value.splits[0]["children"] as? [[Double]], [[0, 44, 349.5, 596], [350.5, 44, 349.5, 596]])
        XCTAssertEqual(value.diagnostics["informalNodeCount"] as? Int, 5)
        XCTAssertTrue(left.reads.contains(.position)); XCTAssertFalse(left.reads.contains(.hidden))
        XCTAssertFalse(root.reads.contains(.position))
    }
    func testForeignWindowIsExcludedBeforeRoleChildrenOrGeometryReads() throws {
        let expected = NSObject(), foreign = Informal(.splitGroup, frame: frame, window: NSObject())
        let root = Informal(.group, children: [foreign], window: expected)
        let value = try observe(root, window: expected)
        XCTAssertTrue(value.splits.isEmpty)
        XCTAssertEqual(foreign.reads, [.window])
    }
    func testMalformedRoleCapturesBoundedTypeAndExactChildPath() throws {
        let window = NSObject(), child = Informal(.group)
        child.values[.role] = NSNumber(value: 4)
        let root = Informal(.group, children: [child], window: window)
        XCTAssertThrowsError(try observe(root, window: window)) { error in
            guard let failure = error as? OwnedCompactSplitGeometry.ObservationFailure else { return XCTFail("Wrong failure: \(error)") }
            XCTAssertEqual(failure.reason, "invalid-informal-role-type")
            XCTAssertEqual(failure.diagnostics["path"] as? [Int], [0])
            XCTAssertEqual(failure.diagnostics["field"] as? String, "AXRole")
            XCTAssertTrue((failure.diagnostics["nodeType"] as? String)?.contains("Informal") == true)
            do { _ = try JSONSerialization.data(withJSONObject: failure.diagnostics) }
            catch { XCTFail("Failure diagnostics are not JSON: \(error)") }
        }
    }
    func testWrongNSValueEncodingRefusesBeforePointAccessor() throws {
        let window = NSObject(), (root, _, left) = tree(window: window)
        left.values[.position] = NSValue(rect: frame)
        XCTAssertThrowsError(try observe(root, window: window)) { error in
            guard let failure = error as? OwnedCompactSplitGeometry.ObservationFailure else { return XCTFail("Wrong failure") }
            XCTAssertEqual(failure.reason, "invalid-informal-point-encoding")
            XCTAssertEqual(failure.diagnostics["path"] as? [Int], [0, 0])
            XCTAssertEqual(failure.diagnostics["field"] as? String, "AXPosition")
        }
    }
    func testUnadvertisedRequiredFrameAttributeIsNeverInvoked() throws {
        let window = NSObject(), (root, _, left) = tree(window: window)
        left.advertised = [.role, .children, .size]
        XCTAssertThrowsError(try observe(root, window: window)) { error in
            XCTAssertEqual((error as? OwnedCompactSplitGeometry.ObservationFailure)?.reason,
                "required-informal-attribute-not-advertised")
        }
        XCTAssertFalse(left.reads.contains(.position))
    }
    func testMalformedChildrenAndCycleRefuseWithActionablePaths() throws {
        let window = NSObject(), root = Informal(.group, window: window)
        root.values[.children] = "not an array"
        XCTAssertThrowsError(try observe(root, window: window)) { error in
            XCTAssertEqual((error as? OwnedCompactSplitGeometry.ObservationFailure)?.reason, "invalid-informal-children-type")
        }
        root.values[.children] = [root]
        defer { root.values[.children] = [] as [Any] }
        XCTAssertThrowsError(try observe(root, window: window)) { error in
            guard let failure = error as? OwnedCompactSplitGeometry.ObservationFailure else { return XCTFail("Wrong failure") }
            XCTAssertEqual(failure.reason, "cyclic-or-duplicate-accessibility-tree")
            XCTAssertEqual(failure.diagnostics["path"] as? [Int], [0])
        }
    }
    func testNonfiniteCoordinatesCannotBecomeInferredValidSplit() throws {
        let window = NSObject(), (root, _, left) = tree(window: window)
        left.values[.position] = NSValue(point: NSPoint(x: CGFloat.nan, y: 144))
        let value = try observe(root, window: window)
        XCTAssertTrue(value.splits.isEmpty)
        let candidates = try XCTUnwrap(value.diagnostics["splitCandidates"] as? [[String: Any]])
        XCTAssertEqual(candidates.count, 1); XCTAssertEqual(candidates[0]["accepted"] as? Bool, false)
    }
    func testAdvertisedAttributeAndChildBoundsRefuseWithoutTraversalGrowth() throws {
        let window = NSObject(), root = Informal(.group, window: window)
        root.advertised = (0..<257).map { NSAccessibility.Attribute(rawValue: "AXFixture\($0)") }
        XCTAssertThrowsError(try observe(root, window: window)) { error in
            XCTAssertEqual((error as? OwnedCompactSplitGeometry.ObservationFailure)?.reason, "bounded-informal-attributes-exceeded")
        }
        XCTAssertTrue(root.reads.isEmpty)
        root.advertised = nil
        root.values[.children] = (0..<2_001).map { _ in Informal(.group) }
        XCTAssertThrowsError(try observe(root, window: window)) { error in
            XCTAssertEqual((error as? OwnedCompactSplitGeometry.ObservationFailure)?.reason, "bounded-owned-accessibility-children-exceeded")
        }
    }
}

/// Local NSView fixtures test registration/measurement only. No window is shown,
/// no SwiftUI layout or physical compact acceptance is claimed by these tests.
@MainActor
final class NativeCompactFrameProbeTests: XCTestCase {
    @MainActor
    private final class Fixture {
        let registry = NativeFixtureLayoutRegistry()
        let a = UUID(), b = UUID()
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 700, height: 640),
            styleMask: [], backing: .buffered, defer: false)
        let content = NSView(frame: NSRect(x: 0, y: 0, width: 700, height: 640))
        var probes: [NativeFixtureLayoutProbeView] = []
        init() throws {
            window.isReleasedWhenClosed = false; window.contentView = content
            try registry.bind(content: content, window: window)
        }
        @discardableResult
        func add(_ tag: NativeFixtureLayoutRegistry.Tag, _ frame: NSRect) -> NativeFixtureLayoutProbeView {
            let view = NativeFixtureLayoutProbeView(registry: registry, tag: tag)
            view.frame = frame; content.addSubview(view); probes.append(view); return view
        }
        func split() {
            add(.split([a, b]), NSRect(x: 0, y: 44, width: 700, height: 596))
            add(.pane(a, in: [a, b]), NSRect(x: 0, y: 44, width: 320, height: 596))
            add(.pane(b, in: [a, b]), NSRect(x: 321, y: 44, width: 379, height: 596))
        }
        func read() throws -> OwnedCompactProbeGeometry.Snapshot {
            try OwnedCompactProbeGeometry.read(registry: registry, content: content, window: window, allowedThreads: [a, b])
        }
        func close() {
            for probe in probes { probe.detach(); probe.removeFromSuperview() }
            probes.removeAll(); registry.close(); window.contentView = nil; window.close()
        }
    }
    func testMeasuredUnequalPanesPreserveActualFramesWithoutBisecting() throws {
        let fixture = try Fixture(); defer { fixture.close() }; fixture.split()
        let value = try fixture.read()
        XCTAssertEqual(value.diagnostics["state"] as? String, "split")
        XCTAssertEqual(value.splits[0]["children"] as? [[Double]], [[0, 44, 320, 596], [321, 44, 379, 596]])
        XCTAssertEqual(value.splits[0]["dividerThickness"] as? Double, 1)
        XCTAssertNil(value.splits[0]["role"]); XCTAssertNil(value.splits[0]["dividerFrame"])
    }
    func testEmptyAndMissingProbeCannotMasqueradeAsSinglePane() throws {
        let fixture = try Fixture(); defer { fixture.close() }
        XCTAssertEqual(try fixture.read().diagnostics["state"] as? String, "pending")
        fixture.split(); fixture.probes[2].detach(); fixture.probes[2].removeFromSuperview()
        XCTAssertEqual(try fixture.read().diagnostics["state"] as? String, "refused")
    }
    func testDuplicateOrOldLayoutCannotSupplyAcceptedSplit() throws {
        let fixture = try Fixture(); defer { fixture.close() }; fixture.split()
        let extra = fixture.add(.pane(fixture.a, in: [fixture.a, fixture.b]), fixture.probes[1].frame)
        XCTAssertEqual(try fixture.read().diagnostics["state"] as? String, "refused")
        extra.detach(); extra.removeFromSuperview()
        fixture.probes[2].update(tag: .pane(fixture.b, in: [fixture.b, fixture.a]))
        XCTAssertEqual(try fixture.read().diagnostics["state"] as? String, "refused")
    }
    func testSingleRequiresOldLiveRegistrationsToBeDismantled() throws {
        let fixture = try Fixture(); defer { fixture.close() }; fixture.split()
        let old = fixture.probes
        for probe in old { probe.removeFromSuperview() }
        fixture.add(.single(fixture.b), NSRect(x: 0, y: 44, width: 700, height: 596))
        XCTAssertEqual(try fixture.read().diagnostics["state"] as? String, "refused")
        for probe in old { probe.detach() }
        let value = try fixture.read()
        XCTAssertEqual(value.diagnostics["state"] as? String, "single")
        XCTAssertEqual((value.diagnostics["singlePane"] as? [String: Any])?["threadID"] as? String, fixture.b.uuidString)
    }
    func testForeignRootAndProbeWindowRefuseBeforeMeasurement() throws {
        let fixture = try Fixture(); defer { fixture.close() }; fixture.split()
        let foreign = NSWindow(contentRect: fixture.content.bounds, styleMask: [], backing: .buffered, defer: false)
        foreign.isReleasedWhenClosed = false
        let foreignContent = NSView(frame: fixture.content.bounds); foreign.contentView = foreignContent
        defer { foreign.contentView = nil; foreign.close() }
        XCTAssertThrowsError(try fixture.registry.snapshot(content: foreignContent, window: foreign))
        foreignContent.addSubview(fixture.probes[2])
        XCTAssertThrowsError(try fixture.read())
    }
    func testHiddenDriftAndOutsideFramesRefuseWithoutCachedGeometry() throws {
        let fixture = try Fixture(); defer { fixture.close() }; fixture.split()
        XCTAssertEqual(try fixture.read().splits.count, 1)
        fixture.probes[1].isHidden = true
        XCTAssertEqual(try fixture.read().diagnostics["state"] as? String, "refused")
        fixture.probes[1].isHidden = false
        fixture.probes[2].frame.origin.x = 300
        XCTAssertTrue(try fixture.read().splits.isEmpty)
        fixture.probes[2].frame.origin.x = 400
        XCTAssertTrue(try fixture.read().splits.isEmpty)
    }
    func testRegistryDoesNotKeepDetachedViewAliveAndCloseRevokesRead() throws {
        let fixture = try Fixture(); defer { fixture.close() }
        weak var observed: NativeFixtureLayoutProbeView?
        do {
            let probe = NativeFixtureLayoutProbeView(registry: fixture.registry, tag: .single(fixture.a))
            observed = probe
        }
        XCTAssertNil(observed)
        XCTAssertEqual(try fixture.registry.snapshot(content: fixture.content, window: fixture.window).registeredCount, 0)
        fixture.registry.close(); XCTAssertThrowsError(try fixture.read())
    }
    func testProbeHasNoIntrinsicSizeHitTargetOrAccessibilityElement() throws {
        let fixture = try Fixture(); defer { fixture.close() }
        let probe = fixture.add(.single(fixture.a), fixture.content.bounds)
        XCTAssertEqual(probe.intrinsicContentSize, NSSize(width: NSView.noIntrinsicMetric, height: NSView.noIntrinsicMetric))
        XCTAssertNil(probe.hitTest(.zero)); XCTAssertFalse(probe.isAccessibilityElement()); XCTAssertFalse(probe.isOpaque)
    }
}


#endif
