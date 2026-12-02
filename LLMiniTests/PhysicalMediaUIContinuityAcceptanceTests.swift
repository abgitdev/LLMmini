import AppKit
import CryptoKit
import Darwin
import Foundation
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

// Opt-in real native media continuity acceptance; see continuation192 evidence.
// No fake model, stream, provider, approval or media extractor is installed.
// Exact package load and disposable workspace bootstrap are programmatic.
// Attach/Send/Pause/Resume/Allow are observed in the real ContentView.
final class PhysicalMediaUIContinuityAcceptanceTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    @MainActor
    func testNativeVideoSendRequiredReadsAndPauseResume() async throws {
        let config = try Configuration.require()
        executionTimeAllowance = 1920
        let harness = try Harness(config)
        var failure: Error?
        do { try await harness.run() } catch { failure = error }
        await harness.cleanup()
        try await harness.finish(failure)
        if let failure { throw failure }
    }

    private enum Model: String {
        case agents, muse
        var name: String { self == .agents ? "Agents-A1-4B" : "Muse-Glimmer-30B-GGUF" }
        var format: ModelPackageFormat { self == .agents ? .mlxSafetensors : .gguf }
        var reasoning: ReasoningStrength { self == .agents ? .none : .low }
    }

    private struct Configuration {
        let output: URL
        let source: URL
        let package: URL
        let model: Model
        let nonce: String

        static func require() throws -> Self {
            let env = ProcessInfo.processInfo.environment
            guard env["LLMINI_PHYSICAL_MEDIA_UI_CONTINUITY"] == "1" else {
                throw XCTSkip("Explicit isolated native physical media continuity opt-in required")
            }
            try requireMedia(env["LLMINI_TEST_HOST"] == "1"
                && env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1", "exclusive-isolated-host-required")
            let model = try XCTUnwrap(env["LLMINI_MEDIA_UI_MODEL"].flatMap(Model.init(rawValue:)))
            let selectedPackage = try PhysicalTestPaths.required("LLMINI_MEDIA_UI_MODEL_PATH", environment: env)
            let rawOutput = try XCTUnwrap(env["LLMINI_MEDIA_UI_OUTPUT"])
            let nonce = try XCTUnwrap(env["LLMINI_MEDIA_UI_NONCE"])
            try requireMedia(UUID(uuidString: nonce) != nil && nonce == nonce.lowercased(), "fresh-lowercase-uuid-required")
            let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
                .deletingLastPathComponent().resolvingSymlinksInPath()
            let allowed = repository.appendingPathComponent(".local").pathComponents
            let output = URL(fileURLWithPath: rawOutput, isDirectory: true).standardizedFileURL
            try requireMedia(rawOutput.hasPrefix("/") && output == output.resolvingSymlinksInPath()
                && output.pathComponents.count > allowed.count
                && Array(output.pathComponents.prefix(allowed.count)) == allowed
                && (try? output.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true,
                "existing-canonical-repository-local-output-required")
            // The source selection is exact and remains read-only. Negative
            // mutation/deletion scenarios belong to separate owned fixtures.
            let source = try PhysicalTestPaths.required("LLMINI_MEDIA_UI_VIDEO_PATH", environment: env)
            try requireMedia(source == source.resolvingSymlinksInPath(), "exact-user-selected-mov-required")
            let identity = try BoundedFileReader.identity(at: source)
            try requireMedia(identity.size > 0 && identity.size <= Int64(AttachmentPolicy.maxVideoBytes),
                "source-exceeds-production-video-bound")
            let package = try ModelSourceSelection.catalogRoot(for: selectedPackage)
            try requireMedia(package.lastPathComponent == model.name, "wrong-model-package")
            for name in ["checkpoint.json", "result.json", "fixture", "attach-panel.png", "attach-panel-ax.txt", "result-window.png", "result-window-ax.txt"] {
                var status = stat()
                let rc = output.appendingPathComponent(name).path.withCString { lstat($0, &status) }
                try requireMedia(rc == -1 && errno == ENOENT, "fresh-one-use-output-required-\(name)")
            }
            return .init(output: output, source: source, package: package, model: model, nonce: nonce)
        }
    }

    @MainActor
    private final class Harness {
        let config: Configuration
        let artifacts: URL
        let workspace: URL
        let policy: WorkspacePathPolicy
        let workspaceBinding: AgentRuntime.WorkspaceRootBinding
        let store: ChatStore
        let thread: ChatThread
        let context: ModelContext
        let skills: AppSkillLibrary
        let personas: AppPersonaLibrary
        let engine: LLMEngine
        let runtime: RuntimeCoordinator
        let controller: ChatController
        let gitMarker = "GIT_" + UUID().uuidString.lowercased()
        let readMarker = "READ_" + UUID().uuidString.lowercased()
        let started = Date()
        let deadline = ContinuousClock.now.advanced(by: .seconds(1800))
        var library: ModelLibrary?
        var window: NSWindow?
        var model: DiscoveredModel?
        var panelObserver: NSObjectProtocol?
        var panel: NSOpenPanel?
        var stage = "setup"
        var instructions = ""
        var ackPath: URL?
        var ackExact: String?
        var stageExtras: [String: Any] = [:]
        var revision = 0
        var lastPublication = Date.distantPast
        var stages: [[String: Any]] = []
        var panelReceipt: [String: Any] = [:]
        var finalUIReceipt: [String: Any] = [:]
        var mediaSamples: [[String: Any]] = []
        var sourceBefore: RegularFileIdentity?
        var sourceSHA256: String?
        var fingerprint: String?
        var generationSettings: ChatGenerationSettings?
        var expectedDiff = ""
        var fixturePrepared = false
        var frozen: AgentAttachmentSnapshot?
        var taskID: UUID?
        var pausedStreams = 0
        var pauseVerified = false
        var resumeVerified = false
        var completionVerified = false
        var cleanupJoined = false
        var cleanupFailure: String?
        var finalAnswer = ""
        var terminalStreams = 0
        var terminalWorkers: [String: Any] = [:]

        var title: String { "LLMmini media continuity — \(config.model.rawValue) — \(config.nonce)" }
        var prompt: String {
            """
            Inspect the attached video using its visual content. Carry out these read-only steps in this exact order.
            Call git_diff with scope=staged.
            Call read_file for `oracle.receipt`.
            The owner may Pause at the staged git_diff approval and Resume this same task. After Resume, complete that inspection and the required file read.
            Return the added GIT_ marker from the staged diff and the READ_ marker from oracle.receipt verbatim, then one short sentence describing something visible in the video. Do not infer geography from the filename. If a visual detail is uncertain, say so.
            Do not write files, alter the index, use commands, delegate, or access any application or memory. No other tools are needed.
            """
        }

        init(_ config: Configuration) throws {
            self.config = config
            artifacts = config.output.appendingPathComponent("fixture", isDirectory: true)
            workspace = artifacts.appendingPathComponent("workspace", isDirectory: true)
            try FileManager.default.createDirectory(at: artifacts, withIntermediateDirectories: false)
            try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: false)
            policy = WorkspacePathPolicy(rootURL: workspace)
            workspaceBinding = try AgentRuntime.WorkspaceRootBinding.capture(path: workspace.path)
            store = try ChatStore(localStoreURL: artifacts.appendingPathComponent("Chats.store"))
            try requireMedia(store.threads.isEmpty && store.persistenceError == nil, "fresh-owned-durable-store-required")
            thread = try store.createThread(mode: .local)
            thread.title = "Owned media continuity"
            thread.agentMode = true
            // Tool context only: never inject the oracle bytes as a folder
            // snippet. .receipt is also outside ProjectContext.textExtensions.
            thread.projectContextEnabled = false
            thread.projectPath = workspace.path
            thread.projectBookmarkData = nil
            thread.workspaceAccessMode = .askEveryTime
            thread.councilEnabled = false
            thread.agentInstructionsEnabled = false
            thread.projectMemoryEnabled = false
            thread.userMemoryEnabled = false
            thread.temperature = 0
            thread.topP = 1
            thread.topK = 0
            thread.minP = 0
            thread.seed = 192
            thread.repetitionPenalty = 1
            thread.repetitionContextSize = ChatGenerationDefaults.repetitionContextSize
            thread.presencePenalty = 0
            thread.presenceContextSize = ChatGenerationDefaults.presenceContextSize
            thread.frequencyPenalty = 0
            thread.frequencyContextSize = ChatGenerationDefaults.frequencyContextSize
            thread.maxTokens = 2048
            thread.thinkingEnabled = config.model.reasoning != .none
            thread.reasoningStrength = config.model.reasoning
            thread.historyLimit = ChatGenerationDefaults.historyLimit
            thread.kvCacheMode = .off
            thread.kvGroupSize = ChatGenerationDefaults.kvGroupSize
            thread.quantizedKVStart = ChatGenerationDefaults.quantizedKVStart
            thread.maxKVSize = ChatGenerationDefaults.maxKVSize
            thread.contextTokens = 0
            thread.activeCompactionSummary = nil
            thread.compactedThroughTimestamp = nil
            thread.compactionCount = 0
            thread.automaticCompactionEnabled = false
            thread.automaticCompactionTriggerRatio = 15.0 / 16.0
            thread.automaticLongTaskContinuation = false
            thread.systemPrompt = "Use the actual local tool results for the user's requested reads. Keep the exact read order and do not repeat a successful read. Describe only what the attached video supports."
            try store.saveLocalChanges()
            context = try XCTUnwrap(thread.modelContext)
            try requireMedia(context.autosaveEnabled
                && context.container.configurations.allSatisfy { !$0.isStoredInMemoryOnly }, "durable-fixture-store-required")
            skills = AppSkillLibrary(rootURL: artifacts.appendingPathComponent("skills"))
            personas = AppPersonaLibrary(storageRootURL: artifacts.appendingPathComponent("personas"), mutationAllowed: { false })
            engine = LLMEngine()
            runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), memoryStore: PersistentMemoryStore())
            runtime.chatAccess = store.persistence
            controller = ChatController(appSkillLibrary: skills, appPersonaLibrary: personas, persistence: store.persistence)
        }

        func run() async throws {
            try publish(initial: true)
            sourceBefore = try BoundedFileReader.identity(at: config.source)
            sourceSHA256 = try await sourceHash(config.source)
            try requireMedia(try await AttachmentPolicy.validationError(images: [], videos: [config.source], documents: []) == nil,
                "production-attachment-admission-failed")
            _ = try policy.createFileExclusively(at: "baseline.receipt", data: Data("baseline\n".utf8))
            _ = try await git(["init", "-q"], label: "init")
            _ = try await git(["add", "--", "baseline.receipt"], label: "baseline-add")
            _ = try await git(["-c", "user.name=Disposable Fixture", "-c", "user.email=fixture@example.invalid", "commit", "--no-gpg-sign", "-qm", "Owned media baseline"], label: "baseline-commit")
            _ = try policy.createFileExclusively(at: "staged.receipt", data: Data((gitMarker + "\n").utf8))
            _ = try policy.createFileExclusively(at: "oracle.receipt", data: Data((readMarker + "\n").utf8))
            _ = try await git(["add", "--", "staged.receipt"], label: "stage")
            expectedDiff = try await git(["diff", "--cached", "--no-ext-diff", "--no-textconv", "--", "staged.receipt"], label: "expected-diff")
            fixturePrepared = true
            try requireMedia(expectedDiff.contains("+" + gitMarker) && !prompt.contains(gitMarker)
                && !prompt.contains(readMarker), "independent-read-markers-required")
            let inspection = try await engine._preflightPackageForTesting(at: config.package)
            try requireMedia(inspection.isLoadable && inspection.kind == .vlm
                && inspection.canonicalURL.lastPathComponent == config.model.name
                && inspection.format == config.model.format
                && inspection.capabilities.videoInput == .declared
                && inspection.capabilities.toolCalling == .declared, "declared-real-video-tool-package-required")
            let selected = DiscoveredModel(inspection: inspection)
            model = selected
            library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(model: selected))
            let library = try XCTUnwrap(library)
            await library.scan()
            // Programmatic exact load is explicitly scoped; this case tests
            // native attachment/submission and recovery, not the model picker.
            try await withThrowingTaskGroup(of: Void.self) { group in
                group.addTask { @MainActor @Sendable [runtime] in try await runtime.load(selected) }
                group.addTask { try await Task.sleep(for: .seconds(180)); throw MediaFailure("model-load-deadline") }
                defer { group.cancelAll() }
                _ = try await group.next()
            }
            try requireMedia(engine.isModelLoaded && engine.loadedModel?.id == selected.id
                && engine.loadedModel?.capabilities.videoInput == .declared
                && engine.loadedModel?.capabilities.toolCalling == .declared
                && engine.isGGUFLoaded == (config.model == .muse)
                && engine._generationStreamStartCountForTesting == 0, "real-loaded-provider-not-established")
            fingerprint = try await engine.revalidateLoadedModelContinuity()
            try requireMedia(library.models == [selected] && library.composerDraft(for: thread.id).snapshot
                == ComposerDraftSnapshot(text: "", images: [], videos: [], documents: []), "empty-single-model-composer-required")
            let content = ContentView(chatController: controller, applicationDelegate: ApplicationDelegate(),
                fixtureSelectedThreads: [thread], fixtureSidebarVisible: true, fixtureRunsIdleMonitor: false)
                .environment(runtime).environment(library).environment(store).environment(skills).environment(personas)
                .environment(\.colorScheme, .dark)
                .frame(minWidth: AppWindowLayoutPolicy.minimumWidth, minHeight: AppWindowLayoutPolicy.minimumHeight)
            let host = NSWindow(contentRect: NSRect(x: 70, y: 60, width: 1128, height: 850),
                styleMask: [.titled, .closable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
            host.title = title; host.isReleasedWhenClosed = false
            host.contentView = NSHostingView(rootView: content); window = host
            host.makeKeyAndOrderFront(nil)
            observeAttachmentPanel()
            try await acknowledge("attach", "Use Attach files in this exact ContentView. In the actual file panel select only the exact videoPath below. While visible, save this owned panel's real PNG and accessibility text to the requested paths. Accept the file and verify one video attachment. Acknowledge before typing or sending.", extra: [
                "videoPath": config.source.path,
                "panelScreenshotPath": config.output.appendingPathComponent("attach-panel.png").path,
                "panelAccessibilityPath": config.output.appendingPathComponent("attach-panel-ax.txt").path])
            try verifyNativeAttachment()
            generationSettings = ChatGenerationSettings(thread: thread)
            try await acknowledge("send", "Type the exact prompt below and click Send in this window. Acknowledge once the user turn appears. Leave any tool approval pending until its own checkpoint appears.", extra: ["prompt": prompt])
            try await wait("first-required-git-approval", seconds: 720) { self.controller.pendingApproval != nil }
            let record = try onlyRecord()
            taskID = record.id
            let user = thread.sortedMessages.filter(\.isUser)
            try requireMedia(user.count == 1 && user[0].content == prompt
                && user[0].imagePaths.isEmpty && user[0].videoPaths == [config.source.path] && user[0].docPaths.isEmpty,
                "exact-native-submission-required")
            let initial = try XCTUnwrap(record.runtimeState)
            frozen = try XCTUnwrap(initial.attachmentSnapshotStorage)
            try verifyFrozen(initial)
            let request = try XCTUnwrap(controller.pendingApproval)
            let call = try XCTUnwrap(initial.contextState.exchanges.last(where: { $0.result == nil })?.call)
            try validateGitApproval(request, call: call)
            try requireMedia(initial.taskContract?.requiredReadPaths == ["oracle.receipt"]
                && initial.taskContract?.requiredGitDiffScopes == [.staged]
                && successfulReads(initial).isEmpty && engine._generationStreamStartCountForTesting > 0,
                "frozen-contract-physical-pass-before-read-required")
            try await sampleMedia("before-native-pause")
            pausedStreams = engine._generationStreamStartCountForTesting
            try await acknowledge("pause", "In this exact pending staged git_diff sheet open “…” and click Pause the task (approval.pauseTask). Wait for Task paused and the sheet to close; acknowledge without clicking Resume.", extra: approval(request, call))
            try await wait("pause-did-not-join") {
                !self.controller.isActive(thread: self.thread) && self.runtime.runSupervisor.state == .idle
                    && self.controller.pendingApproval == nil && record.status == .pausedByUser
            }
            let paused = try durable(.pausedByUser)
            try verifyFrozen(paused)
            let pending = try XCTUnwrap(paused.pendingGitReadApprovalStorage)
            let cancelled = try XCTUnwrap(paused.contextState.exchanges.first { $0.call.id == call.id })
            try requireMedia(pending.taskID == record.id && pending.callID == call.id && pending.approvalID == request.id
                && cancelled.result?.outcomeKindStorage == .cancelled && successfulReads(paused).isEmpty
                && controller.resumableRun(for: thread) === record
                && AgentRuntime.InterruptedToolCallPolicy.firstUnknownSideEffect(in: paused) == nil,
                "paused-read-must-be-unexecuted-durable-and-resumable")
            try preserve(paused, "paused-state.json")
            pauseVerified = true
            try await acknowledge("resume", "Click Resume on the saved task (recovery.action). Wait for a fresh staged git_diff sheet and acknowledge. Leave that sheet unapproved.")
            try await wait("resume-did-not-reask") { self.controller.pendingApproval != nil }
            let freshRequest = try XCTUnwrap(controller.pendingApproval)
            let binding = try XCTUnwrap(freshRequest.gitReadBinding)
            try validateGitApproval(freshRequest, call: binding.call)
            let resumed = try XCTUnwrap(record.runtimeState)
            try verifyFrozen(resumed)
            try requireMedia(try onlyRecord() === record && freshRequest.id != request.id
                && freshRequest.runID != request.runID && binding.taskID == record.id
                && binding.call.id != call.id && binding.call.arguments == call.arguments
                && freshRequest.title == request.title && freshRequest.detail == request.detail
                && engine._generationStreamStartCountForTesting == pausedStreams
                && resumed.pendingGitReadApprovalStorage == nil && successfulReads(resumed).isEmpty
                && resumed.contextState.exchanges.first(where: { $0.call.id == call.id }) == cancelled,
                "fresh-git-reapproval-must-precede-inference-and-native-read")
            resumeVerified = true
            try await acknowledge("allow-once", "Review this exact read-only staged git_diff and owned workspace, then click Allow. Acknowledge after the sheet closes. Do not grant task-wide access or approve any other operation.", extra: approval(freshRequest, binding.call))
            try await wait("physical-read-continuation-did-not-complete", seconds: 720) {
                !self.controller.isActive(thread: self.thread) && self.runtime.runSupervisor.state == .idle
                    && record.status == .completed
            }
            try requireMedia(controller.pendingApproval == nil, "unexpected-approval-remained")
            let final = try durable(.completed)
            try verifyFrozen(final)
            try requireMedia(final.stopReason == .success && final.pendingGitReadApprovalStorage == nil
                && AgentRuntime.InterruptedToolCallPolicy.firstUnknownSideEffect(in: final) == nil,
                "terminal-same-task-success-required")
            let gitReceipts = (final.requiredGitDiffReceiptsStorage ?? []).filter { $0.isValid(in: final) }
            let readReceipts = (final.requiredReadReceiptsStorage ?? []).filter { $0.isValid(in: final) }
            try requireMedia(gitReceipts.count == 1 && gitReceipts[0].scope == .staged
                && gitReceipts[0].exchange.call.id == binding.call.id
                && gitReceipts[0].exchange.result?.content.contains(gitMarker) == true
                && readReceipts.count == 1 && readReceipts[0].relativePath == "oracle.receipt"
                && readReceipts[0].exchange.result?.content.contains(readMarker) == true,
                "both-real-typed-required-read-receipts-required")
            let successes = successfulReads(final)
            try requireMedia(successes.map(\.toolName) == ["git_diff", "read_file"]
                && successes.allSatisfy { $0.providerWasInvokedStorage == true && !$0.wasTruncated },
                "exact-two-real-reads-in-order-no-extra-tools-required")
            finalAnswer = ThinkingParser.parse(thread.sortedMessages.last(where: { $0.role == "assistant" })?.content ?? "").answer
            try requireMedia(!finalAnswer.isEmpty && finalAnswer.utf8.count <= 64 * 1024
                && finalAnswer.contains(gitMarker) && finalAnswer.contains(readMarker)
                && engine._generationStreamStartCountForTesting > pausedStreams,
                "physical-final-answer-must-use-both-independent-read-markers")
            try await sampleMedia("completed-after-real-reads")
            try preserve(final, "completed-state.json")
            try requireMedia(try await engine.revalidateLoadedModelContinuity() == fingerprint,
                "loaded-model-fingerprint-changed")
            try requireMedia(try await git(["diff", "--cached", "--no-ext-diff", "--no-textconv", "--", "staged.receipt"], label: "final-diff") == expectedDiff,
                "staged-owned-oracle-changed")
            try await acknowledge("result", "Inspect the real final answer and expand both read tool cards. Save this exact window's actual PNG and accessibility text to the requested paths. The harness checks transport, read receipts and markers; independently assess the video sentence against the supplied video. Acknowledge without starting another run.", extra: [
                "resultScreenshotPath": config.output.appendingPathComponent("result-window.png").path,
                "resultAccessibilityPath": config.output.appendingPathComponent("result-window-ax.txt").path])
            let resultImage = config.output.appendingPathComponent("result-window.png")
            let resultAX = config.output.appendingPathComponent("result-window-ax.txt")
            try requireMedia(resultImage == resultImage.resolvingSymlinksInPath() && resultAX == resultAX.resolvingSymlinksInPath(), "canonical-final-ui-evidence-required")
            let png = try BoundedFileReader.read(at: resultImage, maximumBytes: 8 * 1024 * 1024)
            let ax = try BoundedFileReader.read(at: resultAX, maximumBytes: 256 * 1024)
            let axText = String(data: ax.data, encoding: .utf8) ?? ""
            try requireMedia(!png.isTruncated && png.data.starts(with: [137,80,78,71,13,10,26,10])
                && NSBitmapImageRep(data: png.data) != nil && !ax.isTruncated
                && axText.contains(gitMarker) && axText.contains(readMarker), "actual-final-ui-with-both-read-markers-required")
            finalUIReceipt = ["pngSHA256": digest(png.data), "axSHA256": digest(ax.data), "externalVisualReviewRequired": true]
            completionVerified = true
        }

        func onlyRecord() throws -> AgentRunRecord {
            try requireMedia(thread.runRecords.count == 1, "one-native-task-required")
            return try XCTUnwrap(thread.runRecords.first)
        }
        func durable(_ status: AgentRunStatus) throws -> AgentRuntime.AgentState {
            let fresh = ModelContext(context.container); fresh.autosaveEnabled = false
            let records = try fresh.fetch(FetchDescriptor<AgentRunRecord>())
            try requireMedia(records.count == 1 && records[0].id == taskID && records[0].status == status,
                "same-task-and-status-not-durable")
            return try XCTUnwrap(records[0].runtimeState)
        }
        func successfulReads(_ state: AgentRuntime.AgentState) -> [AgentRuntime.ToolResult] {
            state.toolHistory.filter { $0.outcomeKindStorage == .succeeded }
        }
        func verifyFrozen(_ state: AgentRuntime.AgentState) throws {
            let snapshot = try XCTUnwrap(frozen)
            let users = thread.sortedMessages.filter(\.isUser)
            try requireMedia(users.count == 1, "original-single-user-message-required")
            let encoder = JSONEncoder(); encoder.outputFormatting = .sortedKeys
            let messageID = try encoder.encode(users[0].persistentModelID).base64EncodedString()
            try requireMedia(state.id == taskID && state.attachmentSnapshotStorage == snapshot
                && snapshot.sourceUserMessageID == messageID && users[0].content == prompt
                && users[0].videoPaths == [config.source.path] && users[0].imagePaths.isEmpty && users[0].docPaths.isEmpty
                && snapshot.videoURLs == [config.source] && snapshot.imageURLs.isEmpty
                && snapshot.documentCount == 0 && snapshot.documentPromptBlock.isEmpty,
                "original-attachment-snapshot-changed")
            try snapshot.validateSources()
            try verifySources()
        }
        func verifySources() throws {
            try requireMedia(try AgentRuntime.WorkspaceRootBinding.capture(path: workspace.path) == workspaceBinding,
                "owned-workspace-identity-changed")
            if let sourceBefore {
                try requireMedia(sourceBefore.matchesContents(of: try BoundedFileReader.identity(at: config.source)),
                    "read-only-owner-video-changed")
            }
            for (path, expected) in [("baseline.receipt", "baseline\n"), ("staged.receipt", gitMarker + "\n"), ("oracle.receipt", readMarker + "\n")] {
                guard FileManager.default.fileExists(atPath: workspace.appendingPathComponent(path).path) else {
                    try requireMedia(!fixturePrepared, "owned-read-oracle-deleted")
                    continue
                }
                let actual = try policy.readFile(at: path, maximumBytes: 1024)
                try requireMedia(!actual.isTruncated && actual.data == Data(expected.utf8), "owned-read-oracle-changed")
            }
        }
        func validateGitApproval(_ request: ApprovalRequest, call: AgentRuntime.ToolCall) throws {
            try requireMedia(controller.pendingApproval === request && controller.canPauseTask(for: request)
                && request.scope == .gitRead && call.name == "git_diff"
                && call.arguments == ["scope": .string("staged")]
                && request.detail.hasPrefix("Workspace: \(ApprovalTextSanitizer.escaped(workspace.path))\n"),
                "unexpected-native-approval")
        }
        func approval(_ request: ApprovalRequest, _ call: AgentRuntime.ToolCall) -> [String: Any] {
            ["approvalID": request.id.uuidString, "approvalTitle": request.title, "approvalDetail": request.detail,
             "callID": call.id.uuidString, "toolName": call.name, "scope": "staged", "workspace": workspace.path]
        }
        func sampleMedia(_ label: String) async throws {
            var value: [String: Any] = ["stage": label, "generationStreamStarts": engine._generationStreamStartCountForTesting,
                "adapter": config.model == .muse ? "real-llama.cpp-GGUF" : "real-MLX"]
            if config.model == .agents {
                let currentSummary = await engine.mediaSafetySummary()
                let summary = try XCTUnwrap(currentSummary)
                try requireMedia(summary.outcome == "prepared" && summary.videoSourceCount == 1
                    && summary.suppliedVideoFrameCounts.count == 1
                    && summary.suppliedVideoFrameCounts.allSatisfy { (1...12).contains($0) }
                    && summary.maximumVideoEdge <= 384 && summary.qwenGridGuardApplied
                    && !summary.preparedVideoGrids.isEmpty
                    && summary.preparedVisionPatches.map { $0 > 0 && $0 <= summary.maximumVisionPatches } == true,
                    "real-MLX-bounded-video-preparation-required")
                value["mlxMediaPreparation"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(summary))
            } else {
                let workers = engine._ggufWorkerSnapshotForTesting
                value["workersStarted"] = workers.startedCount
                value["workersJoined"] = workers.joinedCount
                value["activeWorkers"] = workers.activeWorkerCount
                value["videoEvidenceScope"] = "actual frozen video attachment plus real GGUF workers and production nonempty frame guards; no per-pass frame/tensor diagnostic exposed"
                try requireMedia(workers.startedCount > 0, "real-GGUF-worker-required")
            }
            mediaSamples.append(value)
        }

        func observeAttachmentPanel() {
            panelObserver = NotificationCenter.default.addObserver(forName: NSWindow.didBecomeKeyNotification,
                object: nil, queue: .main) { [weak self] notification in
                guard let panel = notification.object as? NSOpenPanel else { return }
                MainActor.assumeIsolated {
                    guard let self, self.stage.hasSuffix("-attach"), self.panel == nil,
                        panel.canChooseFiles, !panel.canChooseDirectories else { return }
                    self.panel = panel
                    self.panelReceipt = ["hostPID": ProcessInfo.processInfo.processIdentifier,
                        "windowID": panel.windowNumber, "observedAtEpochSeconds": Date().timeIntervalSince1970,
                        "canChooseFiles": panel.canChooseFiles, "canChooseDirectories": panel.canChooseDirectories]
                }
            }
        }
        func verifyNativeAttachment() throws {
            let panel = try XCTUnwrap(panel)
            let draft = try XCTUnwrap(library).composerDraft(for: thread.id)
            try requireMedia(!panel.isVisible && panel.urls.map(\.standardizedFileURL) == [config.source]
                && draft.videos == [config.source] && draft.images.isEmpty && draft.documents.isEmpty
                && draft.text.isEmpty && thread.messages.isEmpty && thread.runRecords.isEmpty
                && engine._generationStreamStartCountForTesting == 0, "actual-panel-and-unsent-native-video-required")
            let image = config.output.appendingPathComponent("attach-panel.png")
            let ax = config.output.appendingPathComponent("attach-panel-ax.txt")
            try requireMedia(image == image.resolvingSymlinksInPath() && ax == ax.resolvingSymlinksInPath(),
                "canonical-native-panel-evidence-required")
            let png = try BoundedFileReader.read(at: image, maximumBytes: 8 * 1024 * 1024)
            let text = try BoundedFileReader.read(at: ax, maximumBytes: 256 * 1024)
            try requireMedia(!png.isTruncated && png.data.starts(with: [137,80,78,71,13,10,26,10])
                && NSBitmapImageRep(data: png.data) != nil && !text.isTruncated
                && String(data: text.data, encoding: .utf8)?.contains(config.source.lastPathComponent) == true,
                "real-external-native-panel-png-and-ax-required")
            panelReceipt["selectedVideo"] = config.source.path
            panelReceipt["pngSHA256"] = digest(png.data)
            panelReceipt["axSHA256"] = digest(text.data)
            if let panelObserver { NotificationCenter.default.removeObserver(panelObserver) }
            self.panelObserver = nil
        }

        func check() throws {
            try Task.checkCancellation()
            try requireMedia(ContinuousClock.now < deadline, "overall-1800-second-deadline")
            if let window { try requireMedia(window.isVisible && window.title == title, "owned-window-closed-or-renamed") }
            try verifySources()
            try requireMedia(engine._generationStreamStartCountForTesting <= 8
                && thread.runRecords.count <= 1 && store.persistenceError == nil,
                "finite-stream-task-or-persistence-bound")
            try requireMedia(thread.agentMode && !thread.projectContextEnabled && thread.projectPath == workspace.path
                && thread.workspaceAccessMode == .askEveryTime && !thread.councilEnabled
                && !thread.agentInstructionsEnabled && !thread.projectMemoryEnabled && !thread.userMemoryEnabled
                && !thread.automaticCompactionEnabled && !thread.automaticLongTaskContinuation,
                "owned-media-task-configuration-drifted")
            if let generationSettings {
                try requireMedia(ChatGenerationSettings(thread: thread) == generationSettings
                    && thread.reasoningStrength == config.model.reasoning
                    && thread.thinkingEnabled == (config.model.reasoning != .none)
                    && thread.maxTokens == 2048 && thread.kvCacheMode == .off
                    && thread.historyLimit == ChatGenerationDefaults.historyLimit,
                    "frozen-actual-loaded-generation-settings-drifted")
            }
            if let record = thread.runRecords.first {
                try requireMedia(![.failed, .cancelled, .pausedResumable, .pausedForContext, .interruptedByShutdown].contains(record.status),
                    "native-task-ended-\(record.status.rawValue): \(record.lastError ?? "")")
                if let state = record.runtimeState {
                    try requireMedia(state.toolHistory.count <= 4
                        && state.toolHistory.allSatisfy { ["git_diff", "read_file"].contains($0.toolName) },
                        "unexpected-tool-or-more-than-finite-read-budget")
                }
            }
            if let request = controller.pendingApproval {
                try requireMedia(request.scope == .gitRead, "unexpected-native-authority-request")
            }
            if Date().timeIntervalSince(lastPublication) >= 0.5 { try publish() }
        }
        func wait(_ reason: String, seconds: Int = 300, until condition: () -> Bool) async throws {
            let until = ContinuousClock.now.advanced(by: .seconds(seconds))
            while !condition() {
                try check(); try requireMedia(ContinuousClock.now < until, reason)
                try await Task.sleep(for: .milliseconds(100))
            }
            try check()
        }
        func acknowledge(_ name: String, _ instruction: String, extra: [String: Any] = [:]) async throws {
            stage = String(format: "%02d", stages.count + 1) + "-" + name
            instructions = instruction; stageExtras = extra
            let ack = config.output.appendingPathComponent("ack-\(stage).txt")
            var status = stat()
            let rc = ack.path.withCString { lstat($0, &status) }
            try requireMedia(rc == -1 && errno == ENOENT, "fresh-stage-ack-required")
            ackPath = ack; ackExact = "ACK \(stage)\n"
            try publish()
            try await wait("operator-stage-deadline") { FileManager.default.fileExists(atPath: ack.path) }
            try requireMedia(ack == ack.resolvingSymlinksInPath(), "symlink-ack-refused")
            let data = try BoundedFileReader.read(at: ack, maximumBytes: 128)
            try requireMedia(!data.isTruncated && data.data == Data(try XCTUnwrap(ackExact).utf8), "exact-stage-ack-required")
            stages.append(["stage": stage, "elapsedSeconds": Date().timeIntervalSince(started)])
            ackPath = nil; ackExact = nil; instructions = ""; stageExtras = [:]
            try publish()
        }
        func publish(initial: Bool = false) throws {
            revision += 1; lastPublication = Date()
            let now = Date().timeIntervalSince1970
            var value: [String: Any] = ["schemaVersion": 1, "revision": revision,
                "status": ackPath == nil ? "observing" : "awaiting-operator", "stage": stage,
                "fixtureNonce": config.nonce, "hostPID": ProcessInfo.processInfo.processIdentifier,
                "windowID": window?.windowNumber as Any? ?? NSNull(), "windowTitle": title,
                "refreshedAtEpochSeconds": now, "expiresAtEpochSeconds": now + 3,
                "instructions": instructions, "modelKey": config.model.rawValue, "modelName": config.model.name,
                "modelLoaded": engine.isModelLoaded, "workspace": workspace.path, "threadID": thread.id.uuidString,
                "taskID": taskID?.uuidString as Any? ?? NSNull(),
                "generationStreamStarts": engine._generationStreamStartCountForTesting,
                "runStatus": thread.runRecords.first?.status.rawValue as Any? ?? NSNull(),
                "pendingApprovalID": controller.pendingApproval?.id.uuidString as Any? ?? NSNull(),
                "pendingApprovalTitle": controller.pendingApproval?.title as Any? ?? NSNull(),
                "acknowledgementPath": ackPath?.path as Any? ?? NSNull(),
                "acknowledgementExactUTF8": ackExact as Any? ?? NSNull(),
                "operatorUIObservationRequired": true]
            value.merge(stageExtras, uniquingKeysWith: { _, new in new })
            try writeMedia(value, config.output.appendingPathComponent("checkpoint.json"), initial: initial)
        }
        func preserve(_ state: AgentRuntime.AgentState, _ name: String) throws {
            let bytes = try JSONEncoder().encode(state)
            try requireMedia(bytes.count <= 4 * 1024 * 1024, "owned-state-evidence-bound")
            try publishExclusive(bytes, artifacts.appendingPathComponent(name))
        }

        func cleanup() async {
            terminalStreams = engine._generationStreamStartCountForTesting
            let workers = engine._ggufWorkerSnapshotForTesting
            terminalWorkers = ["started": workers.startedCount, "joined": workers.joinedCount,
                "active": workers.activeWorkerCount]
            if let panelObserver { NotificationCenter.default.removeObserver(panelObserver) }
            self.panelObserver = nil
            if let panel, panel.isVisible {
                panel.cancel(nil)
                let until = ContinuousClock.now.advanced(by: .seconds(2))
                while panel.isVisible, ContinuousClock.now < until { await cleanupYield() }
                if panel.isVisible || NSApp.modalWindow === panel { cleanupFailure = "owned-panel-cancel-not-joined" }
            }
            await controller.stopAndWait(using: runtime)
            do { try await runtime.shutdown() } catch { cleanupFailure = String(describing: error) }
            if let window {
                for sheet in window.sheets { window.endSheet(sheet); sheet.orderOut(nil) }
                window.contentView = nil; window.close()
            }
            let joined = engine._ggufWorkerSnapshotForTesting
            terminalWorkers["joinedAfterCleanup"] = joined.joinedCount
            cleanupJoined = cleanupFailure == nil && !controller.isActive(thread: thread)
                && controller.pendingApproval == nil && !runtime.runSupervisor.hasActiveRun
                && !runtime.runtimeOperationActive && !engine.isModelLoaded && !runtime.computerApps.isRunning
                && window?.isVisible != true && panel?.isVisible != true && joined.activeWorkerCount == 0
                && !joined.hasActiveGenerationOwner
        }
        func finish(_ failure: Error?) async throws {
            var sourceUnchanged = false
            var finalSourceFailure: String?
            do {
                try verifySources()
                sourceUnchanged = try await sourceHash(config.source) == sourceSHA256
            } catch { finalSourceFailure = String(describing: error) }
            let success = failure == nil && cleanupJoined && pauseVerified && resumeVerified
                && completionVerified && sourceUnchanged
            try writeMedia(["kind": "native-ContentView-physical-video-required-git-read-file-PauseResume",
                "status": success ? "passed-continuity-semantic-review-required" : "failed",
                "failure": failure.map { String(describing: $0) } ?? "",
                "cleanupFailure": cleanupFailure ?? "", "cleanupJoined": cleanupJoined,
                "sourceFailure": finalSourceFailure ?? "", "sourceUnchanged": sourceUnchanged,
                "sourcePath": config.source.path, "sourceSHA256": sourceSHA256 ?? "",
                "modelKey": config.model.rawValue, "packagePath": config.package.path, "packageFingerprint": fingerprint ?? "",
                "actualGenerationSettings": generationReceipt(),
                "fixtureNonce": config.nonce, "hostPID": ProcessInfo.processInfo.processIdentifier,
                "taskID": taskID?.uuidString ?? "", "pauseVerified": pauseVerified, "resumeVerified": resumeVerified,
                "completedVerified": completionVerified, "physicalGenerationStreamStarts": terminalStreams,
                "ggufWorkers": terminalWorkers, "mediaSamples": mediaSamples, "nativePanel": panelReceipt, "nativeFinalUI": finalUIReceipt,
                "finalAnswer": finalAnswer, "stages": stages,
                "setupScope": "owned durable store, programmatic exact package load and frozen workspace; actual ContentView Attach/Send/Pause/Resume/Allow",
                "semanticAcceptance": "not-automatically-assessed", "perPassGGUFFrameInspectionClaimed": false,
                "restartRecoveryClaimed": false, "productionStoreOpened": false, "ownerVideoWasWritableFixture": false],
                config.output.appendingPathComponent("result.json"), initial: true)
            try writeMedia(["schemaVersion": 1, "revision": revision + 1, "status": "closed", "stage": "finished",
                "fixtureNonce": config.nonce, "hostPID": ProcessInfo.processInfo.processIdentifier,
                "resultPath": config.output.appendingPathComponent("result.json").path, "cleanupJoined": cleanupJoined],
                config.output.appendingPathComponent("checkpoint.json"))
            try requireMedia(success, "physical-media-native-continuity-not-accepted")
        }

        func generationReceipt() -> [String: Any] {
            guard let value = generationSettings else { return [:] }
            return ["temperature": value.temperature, "topP": value.topP, "topK": value.topK,
                "minP": value.minP, "seed": value.seed, "maxTokens": value.maxTokens,
                "repetitionPenalty": value.repetitionPenalty, "repetitionContextSize": value.repetitionContextSize,
                "presencePenalty": value.presencePenalty, "presenceContextSize": value.presenceContextSize,
                "frequencyPenalty": value.frequencyPenalty, "frequencyContextSize": value.frequencyContextSize,
                "kvCacheMode": value.kvCacheMode.rawValue, "kvGroupSize": value.kvGroupSize,
                "quantizedKVStart": value.quantizedKVStart, "maxKVSize": value.maxKVSize,
                "thinkingEnabled": config.model.reasoning != .none, "reasoningStrength": config.model.reasoning.rawValue,
                "frozenAt": "native-attachment-accepted-before-Send"]
        }

        // Fixed bootstrap and final read-only Git inspection only. Never model
        // argv; config/hooks/signing/network are isolated, and each child joins.
        func git(_ arguments: [String], label: String) async throws -> String {
            let output = artifacts.appendingPathComponent("git-\(label).txt")
            try Data().write(to: output, options: .withoutOverwriting)
            let handle = try FileHandle(forWritingTo: output)
            defer { try? handle.close() }
            let process = Process()
            TestProcessRegistry.shared.register(process)
            process.executableURL = URL(fileURLWithPath: "/usr/bin/git")
            process.arguments = ["-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false", "-C", workspace.path] + arguments
            process.environment = ["PATH": "/usr/bin:/bin", "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_TERMINAL_PROMPT": "0"]
            process.standardOutput = handle; process.standardError = handle
            try process.run()
            let until = ContinuousClock.now.advanced(by: .seconds(30))
            while process.isRunning {
                if Task.isCancelled || ContinuousClock.now >= until {
                    process.terminate()
                    let grace = ContinuousClock.now.advanced(by: .seconds(2))
                    while process.isRunning, ContinuousClock.now < grace { await cleanupYield() }
                    if process.isRunning { _ = Darwin.kill(process.processIdentifier, SIGKILL) }
                    let killed = ContinuousClock.now.advanced(by: .seconds(2))
                    while process.isRunning, ContinuousClock.now < killed { await cleanupYield() }
                    try requireMedia(!process.isRunning, "fixed-git-child-not-joined")
                    throw MediaFailure("fixed-git-bootstrap-deadline")
                }
                await cleanupYield()
            }
            let result = try BoundedFileReader.read(at: output, maximumBytes: 64 * 1024)
            try requireMedia(process.terminationStatus == 0 && !result.isTruncated, "fixed-git-failed-\(label)")
            return try XCTUnwrap(String(data: result.data, encoding: .utf8))
        }
    }

    private struct Catalog: ModelCatalogScanning {
        let model: DiscoveredModel
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: [model]) }
    }
}

private struct MediaFailure: Error, CustomStringConvertible {
    let description: String
    init(_ value: String) { description = value }
}
private func requireMedia(_ condition: Bool, _ failure: String) throws {
    if !condition { throw MediaFailure(failure) }
}
private func digest(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }
private func writeMedia(_ value: [String: Any], _ url: URL, initial: Bool = false) throws {
    let data = try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys])
    try requireMedia(data.count <= 256 * 1024, "bounded-media-receipt-required")
    if initial { try publishExclusive(data, url) }
    else { try data.write(to: url, options: .atomic) }
}
private func publishExclusive(_ data: Data, _ url: URL) throws {
    // Foundation traps if atomic and withoutOverwriting are combined. Publish
    // a complete same-directory file exclusively; link never replaces a target.
    let temporary = url.deletingLastPathComponent().appendingPathComponent(".media-publication-" + UUID().uuidString)
    try data.write(to: temporary, options: .withoutOverwriting)
    defer { try? FileManager.default.removeItem(at: temporary) }
    try FileManager.default.linkItem(at: temporary, to: url)
}
private func cleanupYield() async {
    await withCheckedContinuation { continuation in
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) { continuation.resume() }
    }
}
private func sourceHash(_ url: URL) async throws -> String {
    let worker = Task.detached(priority: .utility) {
        let before = try BoundedFileReader.identity(at: url)
        try requireMedia(before.size > 0 && before.size <= Int64(AttachmentPolicy.maxVideoBytes), "bounded-video-hash-required")
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256(); var bytes: Int64 = 0
        while true {
            try Task.checkCancellation()
            let chunk = try handle.read(upToCount: 1024 * 1024) ?? Data()
            if chunk.isEmpty { break }
            bytes += Int64(chunk.count)
            try requireMedia(bytes <= before.size && bytes <= Int64(AttachmentPolicy.maxVideoBytes), "source-grew-during-hash")
            hasher.update(data: chunk)
        }
        try requireMedia(bytes == before.size && before.matchesContents(of: try BoundedFileReader.identity(at: url)),
            "source-changed-during-streaming-hash")
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
    return try await withTaskCancellationHandler { try await worker.value } onCancel: { worker.cancel() }
}
