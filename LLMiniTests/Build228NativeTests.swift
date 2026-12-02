import AppKit
import SwiftUI
import SwiftData
import XCTest
@testable import LLMini

@MainActor
final class Build228NativeTests: XCTestCase {
    func testNativeControlEvaluationAndHandoffSurfaces() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_BUILD228_NATIVE_UI"] == "1",
              let raw = env["LLMINI_BUILD228_NATIVE_EVIDENCE"] else {
            throw XCTSkip("Opt in to Build228 isolated native controls; no physical models")
        }
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let evidence = URL(fileURLWithPath: raw).standardizedFileURL
        XCTAssertTrue(evidence.path.hasPrefix(root.appendingPathComponent(".local/verification/").path))
        try FileManager.default.createDirectory(at: evidence, withIntermediateDirectories: true)
        let store = try ChatStore(localStoreURL: evidence.appendingPathComponent("Chats.store"))
        defer { try? store.shutdown() }
        let thread = try store.createThread(mode: .local)
        let session = try store.persistence.session(for: thread.modelContext, operation: "seed Build228 fixture")
        try session.update(thread) {
            $0.title = "Build228 isolated control fixture"; $0.agentMode = true
            $0.projectPath = evidence.path; $0.projectContextEnabled = true
        }
        let record = AgentRunRecord(kind: "agent", goal: "Read the selected project and finish the saved next step.",
            status: .pausedByUser, modelIdentifier: evidence.appendingPathComponent("SourceModel").path, thread: thread)
        try session.insert(record)
        let received = QueuedTurn(prompt: "Explain in Russian / Объясни по-русски", disposition: .steerCurrentRun, thread: thread)
        let applied = QueuedTurn(prompt: "Use technical sources / Используй технические источники", disposition: .steerCurrentRun, thread: thread)
        received.steeringRunID = record.id; applied.steeringRunID = record.id
        try session.insert(received); try session.insert(applied)
        var state = AgentRuntime.AgentState(id: record.id, task: record.goal, maximumSteps: 64)
        state.currentStep = 3
        state.tasks = [.init(title: "Read source / Прочитать исходник", status: .done), .init(title: "Verify result / Проверить результат")]
        state.steeringCorrectionsStorage = [.init(id: applied.id, text: applied.prompt, appliedAfterStep: 3)]
        state.handoffContextStorage = .init(system: "Synthetic native fixture", thinkingEnabled: true,
            reasoningStrength: thread.reasoningStrength, maxTokens: thread.maxTokens)
        let workspace = try AgentRuntime.WorkspaceRootBinding.capture(path: evidence.path)
        let manifest = try AgentRuntime.ToolCapabilityManifest(registeredDefinitions: [], modelVisibleSchemaJSON: "[]",
            modelVisibleToolNames: [], permissionProfile: [.readOnly], modelRuntime: .init(format: .mlx,
                packageFormat: .mlxSafetensors, modelKind: .llm, toolCalling: .declared,
                modelIdentifier: record.modelIdentifier!), workspaceRoot: workspace, computerTarget: nil, mcpServers: [])
        state.toolCapabilityManifestStorage = manifest; state.toolCapabilityManifestSHA256Storage = try manifest.canonicalSHA256()
        state.toolCapabilityManifestPreparationStorage = .frozen; state.workspaceRootBindingStorage = workspace
        state.permissionProfile = manifest.permissionProfile
        state.workspaceRootPathStorage = evidence.path
        record.runtimeState = state
        let message = StoredMessage(role: "user", content: record.goal)
        try session.insert(message); try session.mutate([thread, message]) { message.thread = thread }
        try session.save(operation: "save Build228 fixture")
        let runtime = RuntimeCoordinator()
        let controller = ChatController(persistence: store.persistence)
        let results = evidence.appendingPathComponent("evaluations")
        try FileManager.default.createDirectory(at: results, withIntermediateDirectories: false)
        _ = try PersonalEvaluationEnvelope(runID: "native-no-oracle", model: "Synthetic browser fixture", packageFingerprint: String(repeating: "a", count: 64),
            sourceRevision: "fixture", sourceFingerprint: String(repeating: "b", count: 64), skillFingerprint: String(repeating: "c", count: 64),
            task: "personal-v1/browser", verdict: "noOracle", passed: false, durationSeconds: 12, toolCalls: 2,
            failedToolCalls: 0, failureReason: "No independent browser oracle / Нет независимого оракула браузера", evidence: []).write(in: results)
        let controls = Native228Controls()
        let window = NSWindow(contentRect: .init(x: 0, y: 0, width: 980, height: 790), styleMask: [.titled, .closable], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false; window.title = "Build228 isolated UI acceptance"
        window.contentView = NSHostingView(rootView: Native228View(controls: controls, thread: thread, record: record,
            controller: controller, runtime: runtime, results: results))
        window.center(); window.makeKeyAndOrderFront(nil); NSApplication.shared.activate()
        defer { window.close() }
        try JSONSerialization.data(withJSONObject: ["pid": ProcessInfo.processInfo.processIdentifier,
            "window": window.title, "physicalModels": false, "synthetic": true])
            .write(to: evidence.appendingPathComponent("ready.json"), options: .withoutOverwriting)
        let deadline = Date().addingTimeInterval(900)
        while !controls.finished, Date() < deadline { try await Task.sleep(for: .milliseconds(100)) }
        XCTAssertTrue(controls.finished)
        XCTAssertTrue(controls.selections.contains("en/steerCurrentRun"))
        XCTAssertTrue(controls.selections.contains("ru/steerCurrentRun"))
        XCTAssertTrue(controls.selections.contains("en/interruptAndApply"))
        XCTAssertTrue(controls.selections.contains("ru/interruptAndApply"))
        XCTAssertTrue(Set(["en/F30", "ru/F30", "en/F19", "ru/F19", "en/Results", "ru/Results"]).isSubset(of: controls.visited))
        try JSONSerialization.data(withJSONObject: ["selections": controls.selections, "visited": Array(controls.visited).sorted(),
            "physicalModels": false, "normalOwnerStoreOpened": false], options: [.prettyPrinted, .sortedKeys])
            .write(to: evidence.appendingPathComponent("native-receipt.json"), options: .withoutOverwriting)
        await runtime.engine.unload()
    }
}

@Observable @MainActor private final class Native228Controls {
    var locale = "en"
    var surface = "F05"
    var dark = false
    var finished = false
    var selections: [String] = []
    var visited: Set<String> = []
    let draft = ComposerDraft()
    init() { draft.text = "Refine the remaining work / Уточнить оставшуюся работу" }
}

private struct Native228View: View {
    @Bindable var controls: Native228Controls
    let thread: ChatThread
    let record: AgentRunRecord
    let controller: ChatController
    let runtime: RuntimeCoordinator
    let results: URL
    var body: some View {
        VStack(alignment: .leading) {
            HStack {
                Picker("Language", selection: $controls.locale) { Text("English").tag("en"); Text("Russian").tag("ru") }.frame(width: 190)
                Picker("Surface", selection: $controls.surface) {
                    ForEach(["F05", "F30", "F19", "Results"], id: \.self) { Text($0).tag($0) }
                }.frame(width: 200)
                Toggle("Dark", isOn: $controls.dark)
                Button("Reset draft") { controls.draft.text = "Refine the remaining work / Уточнить оставшуюся работу" }
                Button("Finish fixture") { controls.finished = true }
            }
            Divider()
            Group {
                if controls.surface == "F05" {
                    PromptField(isGenerating: true, isModelLoaded: true, isInputEnabled: true, disabledPlaceholder: "",
                        supportsImages: false, supportsVideo: false, attachmentsEnabled: false, maximumPromptBytes: 16_384,
                        queuedTurns: thread.visibleQueuedTurns, onSend: { _, _, _, _ in false },
                        onQueue: { _, _, _, _, _, disposition in
                            controls.selections.append(controls.locale + "/" + disposition.rawValue); return true
                        }, onRemoveQueuedTurn: { _ in }, onStop: {}, draft: controls.draft, canSteerCurrentRun: true)
                    Spacer()
                } else if controls.surface == "F30" {
                    PersonalModelEvaluationView(runtime: runtime) { _ in }
                } else if controls.surface == "F19" {
                    AgentModelHandoffView(record: record, thread: thread, controller: controller, runtime: runtime, models: [])
                } else {
                    ModelEvaluationsView(directory: results, runtime: runtime)
                }
            }
            .environment(\.locale, Locale(identifier: controls.locale))
            .environment(\.colorScheme, controls.dark ? .dark : .light)
            .id(controls.locale + controls.surface)
        }
        .padding(16).frame(width: 980, height: 790).background(Color(nsColor: .windowBackgroundColor))
        .onChange(of: controls.surface) { _, _ in controls.visited.insert(controls.locale + "/" + controls.surface) }
        .onChange(of: controls.locale) { _, _ in controls.visited.insert(controls.locale + "/" + controls.surface) }
    }
}
