import AppKit
import ApplicationServices
import ScreenCaptureKit
import Foundation
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

/// One opt-in physical-model case. Native picker/approval UI and host restart
/// have separate evidence; this case proves the real model/controller/tool
/// chain against an independently running harmless target.
final class PhysicalQwenComputerUseTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    private struct Failure: Error, CustomStringConvertible {
        let description: String
        init(_ value: String) { description = value }
    }

    @MainActor
    func testQwenInspectsAndPressesOnlyTheSelectedFixtureCounter() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_COMPUTER_QWEN_ACCEPTANCE"] == "1" else {
            throw XCTSkip("Explicit private Computer Use Qwen opt-in required")
        }
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let evidencePath = env["LLMINI_COMPUTER_EVIDENCE_ROOT"],
              let receiptPath = env["LLMINI_COMPUTER_FIXTURE_RECEIPT"],
              let modelPath = env["LLMINI_COMPUTER_MODEL_PATH"], modelPath.hasPrefix("/") else {
            throw Failure("Exact private host, fixture, model and evidence configuration required")
        }
        let evidence = try ownedLocalURL(evidencePath, directory: true)
        let receiptURL = try ownedLocalURL(receiptPath, directory: false)
        let initial = try fixtureReceipt(receiptURL)
        let initialCounter = try XCTUnwrap(initial["primaryCounter"] as? Int)
        let initialSecondaryCounter = try XCTUnwrap(initial["secondaryCounter"] as? Int)
        let initialText = try XCTUnwrap(initial["text"] as? String)
        let fixturePID = try XCTUnwrap(initial["processID"] as? Int)
        let fixtureWindow = try XCTUnwrap(initial["primaryWindowID"] as? Int)
        let nonce = try XCTUnwrap(initial["nonce"] as? String)
        guard initial["primaryControlWindowID"] as? Int == fixtureWindow,
              initial["bundleIdentifier"] as? String == "io.github.abgitdev.llmmini.computer-use-fixture" else {
            throw Failure("Select a fresh primary fixture window before the physical model case")
        }
        let permissionClient = SystemComputerPermissionClient()
        let permissionsBefore = permissionClient.currentState()
        guard permissionsBefore.isReady else {
            throw Failure("The actual test host requires explicit Screen Recording and Accessibility grants before this case")
        }
        let windows = ScreenCaptureComputerClient()
        let available = try await windows.availableWindows()
        let targets = available.filter {
            $0.processID == pid_t(fixturePID) && $0.windowID == UInt32(fixtureWindow)
                && $0.bundleIdentifier == "io.github.abgitdev.llmmini.computer-use-fixture"
                && $0.windowTitle == "LLMmini Computer Use Fixture \(nonce)"
        }
        let target = try XCTUnwrap(targets.count == 1 ? targets.first : nil)
        let workspace = TestFixtureDirectory.root.appendingPathComponent("computer-qwen-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: false)
        let workspaceBinding = try AgentRuntime.WorkspaceRootBinding.capture(path: workspace.path)
        let store = try TemporaryChatStore.makeContainer()
        guard store.configurations.allSatisfy(\.isStoredInMemoryOnly) else { throw Failure("A RAM-only store is required") }
        let context = SwiftData.ModelContext(store)
        context.autosaveEnabled = false
        let thread = ChatThread(systemPrompt: "Use the selected harmless fixture window only. Base your answer on fresh Computer Use observations. Follow the requested action count exactly.")
        thread.isTemporaryStorage = true
        thread.agentMode = true
        thread.projectContextEnabled = true
        thread.projectPath = workspace.path
        thread.workspaceAccessMode = .askEveryTime
        thread.agentInstructionsEnabled = false
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = false
        thread.councilEnabled = false
        thread.kvCacheMode = .off
        thread.reasoningStrength = .none
        thread.maxTokens = 768
        thread.temperature = 0
        thread.seed = 18
        thread.automaticLongTaskContinuation = false
        context.insert(thread)
        try context.save()
        let engine = LLMEngine()
        let coordinator = ComputerUseCoordinator(permissions: permissionClient, windows: windows,
                                                 accessibility: SystemComputerAccessibilityClient())
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(),
                                         memoryStore: PersistentMemoryStore(), computerUse: coordinator)
        let persistence = ChatPersistenceCoordinator(contexts: [context])
        runtime.chatAccess = persistence
        let controller = ChatController(persistence: persistence)
        let prompt = "Use computer_inspect to inspect the selected fixture window. Press the button named Increment primary counter exactly once using computer_perform_action. Inspect the window again and return only the resulting primary counter integer. Use only those two Computer Use tools. Do not modify text, press any other control, inspect other windows, use files, or run commands."
        let started = Date()
        var observations: [[String: Any]] = []
        var handledApprovals: Set<UUID> = []
        var inspections = 0
        var presses = 0
        var failure: Error?
        var finalFixture: [String: Any] = [:]
        executionTimeAllowance = 900
        do {
            let modelURL = URL(fileURLWithPath: modelPath).standardizedFileURL
            let inspection = try await engine._preflightPackageForTesting(at: modelURL)
            guard inspection.canonicalURL.lastPathComponent == "Qwen3.8-27B-4bit",
                  inspection.isLoadable, inspection.capabilities.toolCalling == .declared,
                  await engine.load(DiscoveredModel(inspection: inspection), from: modelURL) else {
                throw Failure("The exact Qwen tool-capable package could not be loaded")
            }
            guard try FileManager.default.contentsOfDirectory(atPath: workspace.path).isEmpty else {
                throw Failure("The selected Agent workspace is not empty")
            }
            let preparation = try runtime.beginComputerWindowSelection(for: thread.runtimeDescriptor)
            let choices = try await runtime.listComputerWindows(for: preparation, thread: thread.runtimeDescriptor)
            guard let selected = choices.first(where: { $0 == target }) else { throw Failure("The original target changed before selection") }
            try await runtime.armComputerTarget(selected, preparation: preparation, for: thread.runtimeDescriptor)
            guard controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime) else {
                throw Failure("ChatController refused the selected-window Agent task")
            }
            print("[ComputerQwen] Actual model/controller run started; only two inspections and one exact fixture press may be approved.")
            let deadline = ContinuousClock.now.advanced(by: .seconds(720))
            while controller.isActive(thread: thread) || runtime.runSupervisor.state != .idle {
                guard ContinuousClock.now < deadline else { throw Failure("Physical Computer Use deadline exceeded") }
                if let request = controller.pendingApproval, handledApprovals.insert(request.id).inserted {
                    var approved = false
                    if request.scope == .computerUse, !request.allowsTaskWideApproval,
                       request.detail.contains(target.displayName) {
                        if request.title == "Inspect selected window?", inspections < 2,
                           (inspections == 0 && presses == 0 || inspections == 1 && presses == 1) {
                            inspections += 1
                            approved = true
                        } else if request.title == "Allow Computer action?", inspections == 1, presses == 0,
                                  request.detail.contains("Element: AXButton — Increment primary counter\nAction: press") {
                            presses += 1
                            approved = true
                        }
                    }
                    observations.append(["id": request.id.uuidString, "title": request.title,
                                         "detail": request.detail, "approvedOnce": approved])
                    controller.respond(to: request, approved: approved, allowAll: false)
                    guard approved else { throw Failure("Unexpected operation was denied: \(request.title)") }
                }
                try await Task.sleep(for: .milliseconds(100))
            }
            finalFixture = try fixtureReceipt(receiptURL)
            let answer = ThinkingParser.parse(thread.sortedMessages.last(where: { $0.role == "assistant" })?.content ?? "").answer
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard finalFixture["processID"] as? Int == fixturePID,
                  finalFixture["primaryWindowID"] as? Int == fixtureWindow,
                  finalFixture["nonce"] as? String == nonce,
                  finalFixture["primaryCounter"] as? Int == initialCounter + 1,
                  finalFixture["secondaryCounter"] as? Int == initialSecondaryCounter,
                  finalFixture["text"] as? String == initialText,
                  inspections == 2, presses == 1,
                  thread.runRecords.count == 1, thread.runRecords.first?.status == .completed,
                  answer == String(initialCounter + 1),
                  engine._generationStreamStartCountForTesting > 0 else {
                throw Failure("The observed action count, unchanged controls, fresh result or completed Agent run did not match the declared case")
            }
            guard runtime.computerUse.target(for: thread.runtimeDescriptor) == nil,
                  runtime.computerUse.preview(for: thread.runtimeDescriptor) == nil else {
                throw Failure("Completed task retained Computer Use selection or preview")
            }
        } catch { failure = error }
        if finalFixture.isEmpty { finalFixture = (try? fixtureReceipt(receiptURL)) ?? [:] }
        var receipt: [String: Any] = [
            "kind": "physical-Qwen-ChatController-selected-window-action",
            "status": failure == nil ? "passed" : "failed", "failure": failure.map(String.init(describing:)) ?? "",
            "hostPID": ProcessInfo.processInfo.processIdentifier,
            "build": Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "",
            "modelPath": modelPath, "prompt": prompt,
            "elapsedSeconds": Date().timeIntervalSince(started),
            "generationStreamStarts": engine._generationStreamStartCountForTesting,
            "runID": thread.runRecords.first?.id.uuidString ?? "",
            "runStatus": thread.runRecords.first?.status.rawValue ?? "missing",
            "assistantMessages": thread.sortedMessages.filter { $0.role == "assistant" }.map(\.content),
            "toolNames": thread.sortedMessages.filter(\.isTool).compactMap(\.toolName),
            "approvals": observations, "fixtureBefore": initial, "fixtureAfter": finalFixture,
            "approvalScope": "Exact scripted one-shot approvals; native approval UI verified separately",
        ]
        await controller.stopAndWait(using: runtime)
        try await runtime.unload()
        guard !engine.isModelLoaded, runtime.runSupervisor.state == .idle,
              !controller.isActive(thread: thread), controller.pendingApproval == nil,
              try AgentRuntime.WorkspaceRootBinding.capture(path: workspace.path) == workspaceBinding else {
            throw Failure("Cleanup did not join; owned workspace retained")
        }
        context.delete(thread)
        try context.save()
        try FileManager.default.removeItem(at: workspace)
        receipt["cleanupJoined"] = true
        receipt["modelUnloaded"] = true
        let output = evidence.appendingPathComponent("computer-qwen-\(UUID().uuidString).json")
        try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
            .write(to: output, options: .withoutOverwriting)
        print("[ComputerQwen] RECEIPT: \(output.path)")
        if let failure { throw failure }
    }

    /// Read-only actual TextEdit association probe; never changes its document.
    @MainActor
    func testNativeTextEditInspectionProbe() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEXTEDIT_NATIVE_PROBE"] == "1" else {
            throw XCTSkip("Explicit isolated TextEdit probe opt-in required")
        }
        guard env["LLMINI_TEST_HOST"] == "1", let evidencePath = env["LLMINI_COMPUTER_EVIDENCE_ROOT"] else {
            throw Failure("Isolated host and local evidence are required")
        }
        let evidence = try ownedLocalURL(evidencePath, directory: true)
        let grants = SystemComputerPermissionClient().currentState()
        guard grants.isReady else { throw Failure("Existing test-host macOS grants are required") }
        let windows = ScreenCaptureComputerClient()
        let candidates = try await windows.availableWindows().filter {
            $0.bundleIdentifier == "com.apple.TextEdit"
                && (env["LLMINI_TEXTEDIT_WINDOW_TITLE"] == nil || $0.windowTitle == env["LLMINI_TEXTEDIT_WINDOW_TITLE"])
        }
        guard candidates.count == 1, let target = candidates.first else {
            throw Failure("Probe requires exactly one open TextEdit window")
        }
        func copy(_ attribute: String, _ element: AXUIElement) -> CFTypeRef? {
            var value: CFTypeRef?
            guard AXUIElementCopyAttributeValue(element, attribute as CFString, &value) == .success else { return nil }
            return value
        }
        func geometry(_ element: AXUIElement) -> [String: Double] {
            var point = CGPoint.zero
            var size = CGSize.zero
            if let value = copy(kAXPositionAttribute, element), CFGetTypeID(value) == AXValueGetTypeID() {
                _ = AXValueGetValue(value as! AXValue, .cgPoint, &point)
            }
            if let value = copy(kAXSizeAttribute, element), CFGetTypeID(value) == AXValueGetTypeID() {
                _ = AXValueGetValue(value as! AXValue, .cgSize, &size)
            }
            return ["x": point.x, "y": point.y, "width": size.width, "height": size.height]
        }
        let app = AXUIElementCreateApplication(target.processID)
        let axWindows = copy(kAXWindowsAttribute, app) as? [AXUIElement] ?? []
        let descriptors: [[String: Any]] = axWindows.map { element in
            ["title": copy(kAXTitleAttribute, element) as? String ?? "",
             "role": copy(kAXRoleAttribute, element) as? String ?? "",
             "subrole": copy(kAXSubroleAttribute, element) as? String ?? "",
             "geometry": geometry(element)]
        }
        var failure: Error?
        var payload = ""
        do {
            try await windows.validate(target)
            let result = try await SystemComputerAccessibilityClient().inspect(target)
            payload = result.modelText
        } catch { failure = error }
        let receipt: [String: Any] = [
            "kind": "read-only-TextEdit-native-association", "status": failure == nil ? "passed" : "failed",
            "failure": failure.map(String.init(describing:)) ?? "", "AXWindows": descriptors,
            "hostPID": ProcessInfo.processInfo.processIdentifier,
            "targetPID": target.processID, "targetWindowID": target.windowID, "targetTitle": target.windowTitle,
            "targetGeometry": ["x": target.frame.origin.x, "y": target.frame.origin.y,
                               "width": target.frame.width, "height": target.frame.height],
            "inspection": payload, "modelLoaded": false, "actionsPerformed": 0]
        let output = evidence.appendingPathComponent("textedit-probe-\(UUID().uuidString).json")
        try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
            .write(to: output, options: .withoutOverwriting)
        print("[TextEditProbe] RECEIPT: \(output.path)")
        if let failure { throw failure }
    }

    private func ownedLocalURL(_ path: String, directory: Bool) throws -> URL {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().resolvingSymlinksInPath()
        let allowed = repository.appendingPathComponent(".local", isDirectory: true).pathComponents
        let url = URL(fileURLWithPath: path, isDirectory: directory).standardizedFileURL
        guard path.hasPrefix("/"), url == url.resolvingSymlinksInPath(),
              url.pathComponents.count > allowed.count,
              Array(url.pathComponents.prefix(allowed.count)) == allowed,
              (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == directory else {
            throw Failure("Native evidence and fixture receipts must already exist under repository .local")
        }
        return url
    }

    private func fixtureReceipt(_ url: URL) throws -> [String: Any] {
        let snapshot = try BoundedFileReader.read(at: url, maximumBytes: 1_048_576)
        guard !snapshot.isTruncated,
              let value = try JSONSerialization.jsonObject(with: snapshot.data) as? [String: Any] else {
            throw Failure("Invalid independent fixture receipt")
        }
        return value
    }
}


/// Native production setup/approval views, physical Qwen, and real TextEdit.
/// The only writable document is an explicitly created repository-local fixture.
final class PhysicalTextEditWorkflowTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    private struct Failure: Error, CustomStringConvertible {
        let description: String
        init(_ value: String) { description = value }
    }

    @MainActor
    func testPhysicalQwenEditsAndReinspectsTextEditThroughNativeApprovals() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEXTEDIT_QWEN"] == "1" else { throw XCTSkip("Explicit native TextEdit/Qwen opt-in required") }
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let evidencePath = env["LLMINI_COMPUTER_EVIDENCE_ROOT"],
              let documentPath = env["LLMINI_TEXTEDIT_DOCUMENT"],
              let modelPath = env["LLMINI_COMPUTER_MODEL_PATH"] else { throw Failure("Missing exact isolated configuration") }
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().resolvingSymlinksInPath()
        let local = repository.appendingPathComponent(".local").pathComponents
        func owned(_ path: String) throws -> URL {
            let url = URL(fileURLWithPath: path).standardizedFileURL
            guard path.hasPrefix("/"), url == url.resolvingSymlinksInPath(),
                  url.pathComponents.count > local.count, Array(url.pathComponents.prefix(local.count)) == local else {
                throw Failure("Evidence and test document must be canonical repository-local paths")
            }
            return url
        }
        let evidence = try owned(evidencePath)
        let document = try owned(documentPath)
        guard FileManager.default.fileExists(atPath: evidence.path), try Data(contentsOf: document).isEmpty else {
            throw Failure("Use an existing evidence directory and an empty owned TextEdit document")
        }
        let workspace = TestFixtureDirectory.root.appendingPathComponent("textedit-agent-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: false)
        let workspaceBinding = try AgentRuntime.WorkspaceRootBinding.capture(path: workspace.path)
        let store = try TemporaryChatStore.makeContainer()
        let context = SwiftData.ModelContext(store)
        context.autosaveEnabled = false
        let thread = ChatThread()
        thread.isTemporaryStorage = true
        thread.agentMode = true
        thread.projectContextEnabled = true
        thread.projectPath = workspace.path
        thread.workspaceAccessMode = .askEveryTime
        thread.agentInstructionsEnabled = false
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = false
        thread.councilEnabled = false
        thread.kvCacheMode = .off
        thread.reasoningStrength = .medium
        thread.maxTokens = 1536
        thread.temperature = 0
        thread.seed = 18
        thread.automaticLongTaskContinuation = false
        context.insert(thread)
        try context.save()
        let runtime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor(), memoryStore: PersistentMemoryStore())
        let persistence = ChatPersistenceCoordinator(contexts: [context])
        runtime.chatAccess = persistence
        let controller = ChatController(persistence: persistence)
        let expected = "Привет из LLMmini"
        let prompt = "Изучи выбранное окно. Впиши в документ «Привет из LLMmini», затем заново проверь текст. Документ не сохраняй."
        var approvals: [[String: Any]] = []
        var failure: Error?
        var observedText = ""
        var window: NSWindow?
        let started = Date()
        executionTimeAllowance = 1200
        do {
            let url = URL(fileURLWithPath: modelPath)
            let package = try await runtime.engine._preflightPackageForTesting(at: url)
            guard package.canonicalURL.lastPathComponent == "Qwen3.8-27B-4bit",
                  package.capabilities.toolCalling == .declared,
                  await runtime.engine.load(DiscoveredModel(inspection: package), from: url) else {
                throw Failure("Exact Qwen package could not load")
            }
            let content = TextEditContent(thread: thread, runtime: runtime, controller: controller, prompt: prompt,
                onApproval: { request, allowed in
                    approvals.append(["title": request.title, "detail": request.detail, "approved": allowed,
                                      "scope": String(describing: request.scope), "id": request.id.uuidString])
                    controller.respond(to: request, approved: allowed, allowAll: false)
                })
            let host = NSWindow(contentRect: NSRect(x: 50, y: 70, width: 780, height: 790),
                                styleMask: [.titled, .closable], backing: .buffered, defer: false)
            host.isReleasedWhenClosed = false
            host.title = "LLMmini TextEdit acceptance — real Qwen"
            host.contentView = NSHostingView(rootView: content)
            host.makeKeyAndOrderFront(nil)
            window = host
            print("[TextEditQwen] Choose only Computer Use Test.txt, then start. Native approvals required.")
            let selectionDeadline = ContinuousClock.now.advanced(by: .seconds(240))
            while thread.runRecords.isEmpty {
                guard host.isVisible, ContinuousClock.now < selectionDeadline else { throw Failure("Native setup deadline") }
                try await Task.sleep(for: .milliseconds(100))
            }
            let deadline = ContinuousClock.now.advanced(by: .seconds(900))
            while controller.isActive(thread: thread) || runtime.runSupervisor.state != .idle {
                guard host.isVisible, ContinuousClock.now < deadline else { throw Failure("Native physical task deadline") }
                try await Task.sleep(for: .milliseconds(100))
            }
            observedText = try Self.text(inDocument: document)
            let approved = approvals.filter { $0["approved"] as? Bool == true }
            guard thread.runRecords.first?.status == .completed,
                  observedText == expected,
                  approved.filter({ $0["title"] as? String == "Inspect selected window?" }).count == 2,
                  approved.filter({ $0["title"] as? String == "Set text in selected window?" }).count == 1,
                  approved.count == 3,
                  approved.contains(where: { ($0["detail"] as? String)?.contains("Exact text: " + expected) == true }),
                  try FileManager.default.contentsOfDirectory(atPath: workspace.path).isEmpty else {
                throw Failure("Exact TextEdit effect, fresh reinspection, approvals or terminal result did not match")
            }
        } catch { failure = error }
        if observedText.isEmpty { observedText = (try? Self.text(inDocument: document)) ?? "" }
        var receipt: [String: Any] = ["kind": "native-TextEdit-real-Qwen-Russian-prompt", "status": failure == nil ? "passed" : "failed",
            "failure": failure.map(String.init(describing:)) ?? "", "prompt": prompt, "reasoning": "medium/on", "document": document.path,
            "observedText": observedText, "approvals": approvals, "elapsedSeconds": Date().timeIntervalSince(started),
            "generationStreamStarts": runtime.engine._generationStreamStartCountForTesting,
            "runStatus": thread.runRecords.first?.status.rawValue ?? "missing", "runError": thread.runRecords.first?.lastError ?? "",
            "assistantMessages": thread.sortedMessages.filter { $0.role == "assistant" }.map(\.content),
            "toolNames": thread.sortedMessages.filter(\.isTool).compactMap(\.toolName)]
        await controller.stopAndWait(using: runtime)
        try await runtime.unload()
        guard !runtime.engine.isModelLoaded, runtime.runSupervisor.state == .idle,
              try AgentRuntime.WorkspaceRootBinding.capture(path: workspace.path) == workspaceBinding else {
            throw Failure("TextEdit task cleanup did not join")
        }
        window?.contentView = nil
        window?.close()
        context.delete(thread)
        try context.save()
        try FileManager.default.removeItem(at: workspace)
        receipt["cleanupJoined"] = true
        receipt["modelUnloaded"] = true
        let output = evidence.appendingPathComponent("textedit-qwen-\(UUID().uuidString).json")
        try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys]).write(to: output, options: .withoutOverwriting)
        print("[TextEditQwen] RECEIPT: \(output.path)")
        if let failure { throw failure }
    }

    @MainActor private struct TextEditContent: View {
        @Bindable var thread: ChatThread
        @Bindable var runtime: RuntimeCoordinator
        @Bindable var controller: ChatController
        let prompt: String
        let onApproval: (ApprovalRequest, Bool) -> Void
        var body: some View {
            VStack(alignment: .leading, spacing: 10) {
                HStack { Text("TextEdit test · real Qwen · Thinking On").font(.headline); Spacer(); TaskAccessControl(thread: thread) }
                Text("Select Computer Use Test.txt. Start the task, move that TextEdit window slightly before approving its first inspection, then approve only the exact inspection/text requests.")
                    .font(.caption).fixedSize(horizontal: false, vertical: true)
                TaskAccessPanel(thread: thread)
                Button("Start TextEdit test") {
                    _ = controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime)
                }.disabled(runtime.computerUse.target(for: thread.runtimeDescriptor)?.windowTitle != "Computer Use Test.txt" || !thread.runRecords.isEmpty)
                Text(controller.pendingApproval == nil ? "Task status: \(thread.runRecords.first?.status.rawValue ?? "not started")" : "Waiting for your approval")
            }.padding(16).frame(width: 780, height: 790).environment(runtime)
                .sheet(item: Binding(get: { controller.pendingApproval }, set: { _ in })) { request in
                    ApprovalSheet(request: request, onResolve: { allowed, _ in onApproval(request, allowed) })
                }
        }
    }

    /// Independent read-only oracle binds TextEdit's AXDocument URL to the owned
    /// file, then reads its text area directly; no production snapshot parser.
    @MainActor private static func text(inDocument document: URL) throws -> String {
        guard let app = NSRunningApplication.runningApplications(withBundleIdentifier: "com.apple.TextEdit").first else {
            throw Failure("TextEdit is not running")
        }
        func value(_ attribute: String, _ element: AXUIElement) -> CFTypeRef? {
            var result: CFTypeRef?
            guard AXUIElementCopyAttributeValue(element, attribute as CFString, &result) == .success else { return nil }
            return result
        }
        let application = AXUIElementCreateApplication(app.processIdentifier)
        let windows = value(kAXWindowsAttribute, application) as? [AXUIElement] ?? []
        let matches = windows.filter { element in
            guard let raw = value(kAXDocumentAttribute, element) as? String, let url = URL(string: raw) else { return false }
            return url.standardizedFileURL == document.standardizedFileURL
        }
        guard matches.count == 1, let window = matches.first else { throw Failure("Exact owned AXDocument window unavailable") }
        var queue = [window]
        var cursor = 0
        var texts: [String] = []
        while cursor < queue.count, cursor < 300 {
            let element = queue[cursor]; cursor += 1
            if value(kAXRoleAttribute, element) as? String == "AXTextArea", let text = value(kAXValueAttribute, element) as? String { texts.append(text) }
            queue += Array((value(kAXChildrenAttribute, element) as? [AXUIElement] ?? []).prefix(max(0, 300 - queue.count)))
        }
        guard texts.count == 1, let text = texts.first else { throw Failure("Exact owned TextEdit text area unavailable") }
        return text
    }
}
