import AppKit
import CoreGraphics
import CoreText
import CryptoKit
import Darwin
import Foundation
import PDFKit
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

#if DEBUG
final class NativeKnowledgeUIAcceptanceTests: XCTestCase {
    @MainActor
    func testNativeGGUFKnowledgeFolderIndexQuestionAndPDFPreview() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_KNOWLEDGE_UI_ACCEPTANCE"] == "1" else { throw XCTSkip("Explicit isolated real Knowledge UI opt-in required") }
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let nonce = env["LLMINI_KNOWLEDGE_UI_NONCE"], nonce.range(of: "^[a-f0-9]{32}$", options: .regularExpression) != nil,
              let output = env["LLMINI_KNOWLEDGE_UI_OUTPUT"], let sourceSHA = env["LLMINI_KNOWLEDGE_UI_SOURCE_SHA256"],
              sourceSHA == Self.sha(try Data(contentsOf: URL(fileURLWithPath: #filePath))) else { throw Failure("exact-isolated-current-test-required") }
        executionTimeAllowance = 1_530
        let deadline = ContinuousClock.now.advanced(by: .seconds(1_500))
        let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().resolvingSymlinksInPath()
        let answer = repo.appendingPathComponent(".local/fixtures/test-models/Qwen3.5-0.8B-GGUF-8fea6208")
        let encoder = repo.appendingPathComponent(".local/fixtures/test-models/intfloat-e5-small-v2-ffb93f3bd4047442299a41ebb6fa998a38507c52")
        guard env["LLMINI_KNOWLEDGE_UI_ANSWER_PATH"] == answer.path, env["LLMINI_KNOWLEDGE_UI_ENCODER_PATH"] == encoder.path,
              answer == answer.resolvingSymlinksInPath(), encoder == encoder.resolvingSymlinksInPath() else { throw Failure("declared-original-package-paths-required") }
        let inspection = try await ModelPackageProbe.probe(at: answer)
        guard inspection.isLoadable, inspection.format == .gguf, inspection.canonicalURL == answer else { throw Failure("actual-GGUF-package-probe-required") }
        let harness = try Harness(output: Self.ownedOutput(output, repo: repo), nonce: nonce, sourceSHA: sourceSHA,
            model: DiscoveredModel(inspection: inspection), encoder: encoder, deadline: deadline)
        var failure: Error?
        do { try await harness.run() } catch { failure = error }
        await harness.cleanup()
        try harness.finish(failure)
        if let failure { throw failure }
    }
    private struct Failure: Error, CustomStringConvertible { let description: String; init(_ value: String) { description = value } }
    private struct Catalog: ModelCatalogScanning {
        let models: [DiscoveredModel]
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: models) }
    }
    private struct Stage {
        let name: String, instructions: String, seconds: Int
        let checks: [String: Bool]
    }
    @MainActor
    private final class Harness {
        let output: URL, fixture: URL, sourceFolder: URL, encoderPath: URL
        let nonce: String, sourceSHA: String, marker: String, expectedQuestion: String
        let store: ChatStore, thread: ChatThread, skills: AppSkillLibrary, personas: AppPersonaLibrary
        let owners: DualModelRuntimeOwners, routing: ChatModelRouting, library: ModelLibrary
        let application: KnowledgeApplicationCoordinator, model: DiscoveredModel
        let identity: ComputerAppProcessIdentity, executableSHA: String, deadline: ContinuousClock.Instant
        let layoutRegistry = NativeFixtureLayoutRegistry(), started = Date()
        let sourceBytes: [String: Data], sourceHashes: [String: String]
        var window: NSWindow?, hostingRead: (() -> [String: Any])?, timer: Timer?, trace: FileHandle?
        var stageIndex = 0, revision = 0, traceBytes = 0
        var samples: [[String: Any]] = [], sampleHashes: [Int: String] = [:], results: [[String: Any]] = []
        var geometryFailure: String?, acceptedGeometry: [String: Any]?, cleanupErrors: [String] = []
        var completed = false, joined = false, loadedFingerprint: String?
        var initialBinding: KnowledgeBinding?, initialEncoder: KnowledgeEncoderSelection?, generation: KnowledgeGeneration?
        var receipt: KnowledgeRetrievalReceipt?, reference: KnowledgeCitationReference?, pdfCitationID: String?
        var assistantPersistentID: Data?, rawAnswer: String?, modelCitationPresent = false
        var title: String { "LLMmini — Knowledge UI \(nonce)" }
        var modelStreams: Int { owners.primary.runtime.engine._generationStreamStartCountForTesting }
        var stages: [Stage] { [
            .init(name: "01-folder", instructions: "Open composer Model. Choose Use → Knowledge folder, then click the declared Qwen3.5 0.8B GGUF model row to save that use. Click Open Knowledge… → Choose folder…; use the real directory panel to select \(sourceFolder.path). Leave Knowledge open. Verify the exact path, reachable controls and compact window; do not load or send yet.", seconds: 180,
                checks: ["knowledgeUseSaved": true, "exactSourcePathVisible": true, "knowledgeDoneReachable": true, "compactControlsReachable": true]),
            .init(name: "02-encoder", instructions: "Click Choose encoder package… and select \(encoderPath.path) through the real directory panel. Wait for real package inspection. Verify the exact E5 path and enabled Enable Knowledge and load answer model button. Keep the Knowledge sheet open; do not load yet.", seconds: 240,
                checks: ["exactEncoderPathVisible": true, "enableKnowledgeReachable": true, "knowledgeDoneReachable": true, "compactControlsReachable": true]),
            .init(name: "03-answer-loaded", instructions: "Click Enable Knowledge and load answer model exactly once. Wait for completion; do not use Load selected model. Verify Unload answer model and end Knowledge mode is available and Build index is enabled. No question or index action yet.", seconds: 240,
                checks: ["knowledgeModeEnabled": true, "buildIndexEnabled": true, "unloadAnswerModelReachable": true, "compactControlsReachable": true]),
            .init(name: "04-index-built", instructions: "Click Build index once. Wait for Preparing Knowledge… to finish. Verify 2 documents, 3 passages, 0 skipped and the new Refresh index label. This first Build index invokes the real refresh API; do not rebuild again. Keep the sheet open.", seconds: 240,
                checks: ["twoDocumentsThreePassages": true, "zeroSkipped": true, "refreshIndexReachable": true, "knowledgeDoneReachable": true]),
            .init(name: "05-question", instructions: "Click Done and dismiss the model popover. Enter exactly this question into the real composer and Send once: \(expectedQuestion) Wait until the actual answer finishes. Inspect the answer and Retrieved sources buttons. Do not edit/retry/regenerate. A source button is distinct from a citation in the answer's own prose.", seconds: 360,
                checks: ["actualAnswerFinished": true, "retrievedSourceButtonsVisible": true, "answerAndSourceLabelsReadable": true, "compactComposerReachable": true]),
            .init(name: "06-pdf-preview", instructions: "Click the Retrieved sources button for handbook.pdf · p. 2 (its K number comes from the actual receipt). Leave the preview open for capture. Verify the title/page and visible backup code against the completed answer; it must be the actual rendered PDF page, not an excerpt substituted by the test. Do not click Done until this stage is acknowledged; owned cleanup will dismiss the sheet afterward.", seconds: 180,
                checks: ["handbookPageTwoTitle": true, "actualPDFPageRendered": true, "backupCodeVisibleOnPage": true, "previewDoneReachable": true, "compactWindowPreserved": true])
        ] }

        init(output: URL, nonce: String, sourceSHA: String, model: DiscoveredModel, encoder: URL, deadline: ContinuousClock.Instant) throws {
            self.output = output; self.nonce = nonce; self.sourceSHA = sourceSHA; self.model = model; encoderPath = encoder; self.deadline = deadline
            guard try FileManager.default.contentsOfDirectory(atPath: output.path).isEmpty else { throw Failure("fresh-empty-output-required") }
            fixture = output.appendingPathComponent("fixture-\(nonce)", isDirectory: true)
            sourceFolder = fixture.appendingPathComponent("sources", isDirectory: true)
            marker = "ORBIT-" + String(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(12))
            expectedQuestion = "According to the observatory handbook, what is the backup code? Give only the exact code and its source citation in brackets."
            try FileManager.default.createDirectory(at: sourceFolder, withIntermediateDirectories: true)
            let pdf = try Self.makePDF(marker: marker)
            sourceBytes = ["notes.txt": Data("The observatory opens at nine in the morning.\n".utf8), "handbook.pdf": pdf]
            sourceHashes = sourceBytes.mapValues { NativeKnowledgeUIAcceptanceTests.sha($0) }
            for (name, bytes) in sourceBytes { try bytes.write(to: sourceFolder.appendingPathComponent(name), options: .withoutOverwriting) }
            let knowledgeRoot = fixture.appendingPathComponent("knowledge", isDirectory: true)
            try FileManager.default.createDirectory(at: knowledgeRoot, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
            store = try ChatStore(localStoreURL: fixture.appendingPathComponent("Chats.store"))
            guard store.threads.isEmpty, store.persistenceError == nil else { throw Failure("fresh-owned-store-required") }
            thread = try store.createThread(mode: .local)
            try store.updateChatSettings(thread, operation: "prepare owned Knowledge UI conversation") {
                $0.title = "Knowledge \(nonce)"; $0.agentMode = false; $0.councilEnabled = false
                $0.projectContextEnabled = false; $0.agentInstructionsEnabled = false; $0.userMemoryEnabled = false; $0.projectMemoryEnabled = false
                $0.thinkingEnabled = false; $0.reasoningStrength = .none; $0.kvCacheMode = .off; $0.contextTokens = 4_096
                $0.systemPrompt = "Answer text questions using the supplied source excerpts. Do not invent a source citation."
            }
            library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(models: [model]))
            skills = AppSkillLibrary(rootURL: fixture.appendingPathComponent("skills"))
            personas = AppPersonaLibrary(storageRootURL: fixture.appendingPathComponent("personas"), mutationAllowed: { false })
            owners = try DualModelRuntimeOwners(store: store, appSkillLibrary: skills, appPersonaLibrary: personas, sharedMemoryStore: PersistentMemoryStore())
            routing = ChatModelRouting(owners: owners, store: store)
            routing.restoreRoutes(); routing.installControllerAdmission(library: library)
            application = try KnowledgeApplicationCoordinator(store: store, owners: owners, routing: routing, library: library, localDirectory: knowledgeRoot)
            let bundle = try XCTUnwrap(Bundle.main.bundleIdentifier)
            identity = try XCTUnwrap(ComputerAppProcessIdentity.live(bundleIdentifier: bundle, processID: ProcessInfo.processInfo.processIdentifier))
            let executable = try XCTUnwrap(Bundle.main.executableURL?.absoluteURL)
            guard executable.resolvingSymlinksInPath().path == identity.executablePath else { throw Failure("host-executable-mismatch") }
            executableSHA = NativeKnowledgeUIAcceptanceTests.sha(try Data(contentsOf: executable))
        }

        static func makePDF(marker: String) throws -> Data {
            let bytes = NSMutableData()
            guard let consumer = CGDataConsumer(data: bytes as CFMutableData) else { throw Failure("owned-PDF-consumer") }
            var box = CGRect(x: 0, y: 0, width: 612, height: 792)
            guard let context = CGContext(consumer: consumer, mediaBox: &box, nil) else { throw Failure("owned-PDF-context") }
            for text in ["Observatory handbook. This page records opening hours only.", "The observatory backup code is \(marker)."] {
                context.beginPDFPage(nil)
                let string = NSAttributedString(string: text, attributes: [NSAttributedString.Key(kCTFontAttributeName as String): CTFontCreateWithName("Helvetica" as CFString, 12, nil)])
                context.textMatrix = .identity; context.textPosition = CGPoint(x: 36, y: 720)
                CTLineDraw(CTLineCreateWithAttributedString(string), context)
                context.endPDFPage()
            }
            context.closePDF()
            let data = bytes as Data
            guard data.count < 128 * 1_024, let document = PDFDocument(data: data), document.pageCount == 2,
                  document.page(at: 0)?.string?.contains(marker) == false, document.page(at: 1)?.string?.contains(marker) == true else { throw Failure("owned-two-page-text-PDF-required") }
            return data
        }

        func run() async throws {
            await library.scan()
            guard library.models.map(\.id) == [model.id], library.scanError == nil, !expectedQuestion.contains(marker), !thread.systemPrompt.contains(marker) else { throw Failure("actual-declared-model-or-unseen-marker-required") }
            try Self.publishNew(try JSONSerialization.data(withJSONObject: ["nonce": nonce, "expectedMarker": marker, "question": expectedQuestion,
                "sourceFolder": sourceFolder.path, "sourceHashes": sourceHashes, "pdfMarkerPage": 2], options: [.sortedKeys]), to: output.appendingPathComponent("fixture-oracle.json"))
            try present()
            for index in stages.indices {
                stageIndex = index
                refreshGeometry(); try check()
                let stage = stages[index], checkpoint = try publish(stage)
                let ack = try await awaitEvidence(stage, checkpoint: checkpoint)
                try verifyGeometry(index)
                try await verifyStage(index)
                results.append(["stage": stage.name, "status": "passed", "operatorEvidence": ack, "geometry": acceptedGeometry ?? [:], "state": try stateJSON()])
            }
            completed = true
        }

        func verifyStage(_ index: Int) async throws {
            try check()
            let choice = try XCTUnwrap(routing.choice(for: thread))
            guard choice.use == .retrievalText, choice.modelIdentifier == model.id,
                  try routing.route(for: thread, library: library).laneID == owners.primary.id else { throw Failure("actual-primary-Knowledge-choice-required") }
            let state = try application.state(thread.runtimeDescriptor.identity)
            let binding = try XCTUnwrap(state.binding)
            guard binding.root.path == sourceFolder.path, binding.threadID == thread.id, binding.storage == .local else { throw Failure("actual-selected-owned-folder-required") }
            if let initialBinding { guard binding == initialBinding else { throw Failure("folder-selection-replaced") } } else { initialBinding = binding }
            if index == 0 {
                guard state.encoderSelection == nil, state.generation == nil else { throw Failure("encoder-or-generation-entered-before-stage") }
            } else {
                let selection = try XCTUnwrap(state.encoderSelection)
                guard selection.package.root.path == encoderPath.path else { throw Failure("actual-selected-E5-required") }
                try selection.withPackageAccess { try $0.revalidate() }
                if let initialEncoder { guard selection == initialEncoder else { throw Failure("encoder-selection-replaced") } } else { initialEncoder = selection }
            }
            if index <= 1 {
                guard !owners.isRetrievalTextMode, owners.primary.runtime.engine.isModelLifecycleFullyReleased,
                      modelStreams == 0, !owners.admission.hasAuxiliaryReservation else { throw Failure("no-native-model-before-explicit-setup") }
            } else {
                guard owners.isRetrievalTextMode, owners.primary.runtime.engine.loadedModel?.id == model.id,
                      !application.busy, !owners.admission.hasAuxiliaryReservation else { throw Failure("actual-loaded-model-and-joined-encoder-required") }
                let fingerprint = try await owners.primary.runtime.engine.revalidateLoadedModelContinuity()
                if let loadedFingerprint { guard fingerprint == loadedFingerprint else { throw Failure("answer-package-replaced") } } else { loadedFingerprint = fingerprint }
            }
            if index < 3 { guard state.generation == nil else { throw Failure("index-built-before-declared-action") } }
            if index >= 3 {
                let built = try XCTUnwrap(state.generation)
                try KnowledgeIndexValidation.generation(built, binding: binding)
                guard built.documents.count == 2, built.chunks.count == 3, built.skipped.isEmpty,
                      Set(built.documents.map(\.path)) == Set(sourceBytes.keys),
                      built.documents.allSatisfy({ sourceHashes[$0.path] == $0.sha256 }),
                      built.chunks.filter({ $0.span.text.contains(marker) }).count == 1,
                      built.chunks.allSatisfy({ $0.vector.count == 384 && $0.vector.allSatisfy(\.isFinite) }) else { throw Failure("actual-owned-E5-generation-mismatch") }
                if let generation { guard built == generation else { throw Failure("generation-replaced-or-rebuilt") } }
                else { generation = built; try export(built, name: "generation.json") }
            }
            if index < 4 { guard thread.messages.isEmpty, modelStreams == 0 else { throw Failure("question-entered-before-declared-action") } }
            if index >= 4 {
                guard !owners.primary.controller.isGenerating, !owners.primary.runtime.runSupervisor.hasActiveRun,
                      modelStreams == 1, thread.sortedMessages.count == 2 else { throw Failure("one-finished-real-answer-required") }
                let messages = thread.sortedMessages, user = messages[0], assistant = messages[1]
                guard user.role == "user", user.content == expectedQuestion, !user.content.contains(marker),
                      assistant.role == "assistant", assistant.content.utf8.count <= 64 * 1_024 else { throw Failure("actual-user-and-assistant-pair-required") }
                assistantPersistentID = try KnowledgeHash.encode(assistant.persistentModelID)
                rawAnswer = assistant.content
                let answer = ThinkingParser.parse(assistant.content).answer
                let ref = try XCTUnwrap(KnowledgeCitationReference.decode(assistant.knowledgeCitationData))
                let retrieved = try XCTUnwrap(state.receipts.first { $0.id == ref.receiptID })
                guard state.receipts.count == 1, try KnowledgeCitationReference(receipt: retrieved) == ref,
                      retrieved.threadID == thread.id, retrieved.querySHA256 == KnowledgeHash.text(expectedQuestion),
                      retrieved.generationID == generation?.id else { throw Failure("actual-durable-receipt-reference-mismatch") }
                let hit = try XCTUnwrap(retrieved.hits.first { $0.document.path == "handbook.pdf" && $0.span.locator == .pdfPage(2) && $0.span.text.contains(marker) })
                let cited = answer.contains("[\(hit.citationID)]")
                // Persist the distinction before refusing a model citation omission.
                receipt = retrieved; reference = ref; pdfCitationID = hit.citationID
                modelCitationPresent = cited
                try export(retrieved, name: "retrieval.json"); try export(ref, name: "citation-reference.json")
                try export(["assistantPersistentIDBase64": assistantPersistentID!.base64EncodedString(), "rawContent": assistant.content, "answer": answer,
                    "expectedMarker": marker, "pdfCitationID": hit.citationID, "modelCitationPresent": cited] as [String: Any], name: "answer.json")
                guard answer.contains(marker) else { throw Failure("real-answer-missing-independent-source-code") }
                guard cited else { throw Failure("retrieved-button-present-but-real-model-citation-missing") }
                if index == 5 {
                    guard case .pdf(let bytes, let page) = try await application.coordinator.preview(reference: ref, citationID: hit.citationID, for: thread.runtimeDescriptor.identity),
                          page == 2, NativeKnowledgeUIAcceptanceTests.sha(bytes) == sourceHashes["handbook.pdf"] else { throw Failure("actual-receipt-bound-PDF-preview-required") }
                }
            }
        }

        func check() throws {
            try Task.checkCancellation()
            if let geometryFailure { throw Failure("geometry-observation: \(geometryFailure)") }
            let conditions: [(String, Bool)] = [
                ("deadline", ContinuousClock.now < deadline), ("window-visible", window?.isVisible == true),
                ("window-title", window?.title == title), ("window-number", (window?.windowNumber ?? 0) > 0),
                ("process-identity", ComputerAppProcessIdentity.live(bundleIdentifier: identity.bundleIdentifier, processID: identity.processID) == identity),
                ("output-path", output == output.resolvingSymlinksInPath()), ("fixture-path", fixture == fixture.resolvingSymlinksInPath()),
                ("source-path", sourceFolder == sourceFolder.resolvingSymlinksInPath()),
                ("one-chat", store.threads.count == 1), ("same-chat", store.threads.first === thread),
                ("agent-disabled", !thread.agentMode), ("council-disabled", !thread.councilEnabled),
                ("project-context-disabled", !thread.projectContextEnabled), ("project-unselected", thread.projectPath == nil),
                ("user-memory-disabled", !thread.userMemoryEnabled), ("project-memory-disabled", !thread.projectMemoryEnabled),
                ("secondary-released", owners.secondary.runtime.engine.isModelLifecycleFullyReleased),
                ("secondary-idle", !owners.secondary.runtime.runSupervisor.hasActiveRun),
                ("secondary-no-stream", owners.secondary.runtime.engine._generationStreamStartCountForTesting == 0),
                ("primary-stream-bound", modelStreams <= 1), ("no-tool-approval", owners.primary.controller.pendingApproval == nil),
                ("computer-idle", !owners.primary.runtime.computerApps.isRunning)
            ]
            let failed = conditions.filter { !$0.1 }.map { $0.0 }
            guard failed.isEmpty else { throw Failure("owned-Knowledge-UI-boundary-changed: " + failed.joined(separator: ",")) }
            guard Set(try FileManager.default.contentsOfDirectory(atPath: sourceFolder.path)) == Set(sourceBytes.keys) else { throw Failure("source-tree-changed") }
            for (name, bytes) in sourceBytes {
                let url = sourceFolder.appendingPathComponent(name)
                guard url == url.resolvingSymlinksInPath(), try BoundedFileReader.read(at: url, maximumBytes: 128 * 1_024).data == bytes else { throw Failure("owned-read-only-source-changed") }
            }
        }

        func stateJSON() throws -> [String: Any] {
            let state = try application.state(thread.runtimeDescriptor.identity), choice = try routing.choice(for: thread)
            return ["chatID": thread.id.uuidString, "laneID": owners.primary.id.uuidString,
                "choiceID": choice?.modelIdentifier as Any? ?? NSNull(), "choiceRevision": choice?.revision.uuidString as Any? ?? NSNull(),
                "sourcePath": state.binding?.root.path as Any? ?? NSNull(), "encoderPath": state.encoderSelection?.package.root.path as Any? ?? NSNull(),
                "encoderFingerprint": state.encoderSelection?.package.fingerprint as Any? ?? NSNull(),
                "generationID": state.generation?.id.uuidString as Any? ?? NSNull(), "documents": state.generation?.documents.count ?? 0,
                "chunks": state.generation?.chunks.count ?? 0, "skipped": state.generation?.skipped.count ?? 0,
                "retrievalTextMode": owners.isRetrievalTextMode, "busy": application.busy, "auxiliaryReserved": owners.admission.hasAuxiliaryReservation,
                "modelStreams": modelStreams, "answerFingerprint": loadedFingerprint as Any? ?? NSNull(),
                "modelCitationPresent": modelCitationPresent, "pdfCitationID": pdfCitationID as Any? ?? NSNull()]
        }
        func present() throws {
            let view = ContentView(chatController: owners.primary.controller, applicationDelegate: ApplicationDelegate(),
                fixtureSelectedThreads: [thread], fixtureSidebarVisible: false, fixtureRunsIdleMonitor: false,
                fixtureLayoutRegistry: layoutRegistry)
                .environment(owners.primary.runtime).environment(library).environment(store).environment(skills).environment(personas)
                .environment(\.chatModelRouting, routing).environment(\.knowledgeApplication, application)
                .frame(minWidth: AppWindowLayoutPolicy.minimumWidth, minHeight: AppWindowLayoutPolicy.minimumHeight)
            var selectedWorkarea: NSRect?
            for screen in NSScreen.screens {
                let frame = screen.visibleFrame
                guard frame.width >= 740, frame.height >= 680 else { continue }
                if let selected = selectedWorkarea {
                    if frame.width * frame.height > selected.width * selected.height { selectedWorkarea = frame }
                } else { selectedWorkarea = frame }
            }
            guard let visible = selectedWorkarea else { throw Failure("owned-workarea-too-small") }
            let host = NSWindow(contentRect: .init(x: visible.minX + 20, y: visible.minY + 20, width: 700, height: 640),
                styleMask: [.titled, .closable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
            host.isReleasedWhenClosed = false; host.title = title
            let hosting = NSHostingView(rootView: view)
            hostingRead = { [weak hosting] in
                guard let hosting else { return [:] }
                return ["sizingOptions": hosting.sizingOptions.rawValue,
                    "intrinsic": Self.size(hosting.intrinsicContentSize), "fitting": Self.size(hosting.fittingSize)]
            }
            host.contentView = hosting; window = host
            try layoutRegistry.bind(content: hosting, window: host)
            let fd = Darwin.open(output.appendingPathComponent("geometry-trace.jsonl").path, O_WRONLY | O_APPEND | O_CREAT | O_EXCL | O_NOFOLLOW, 0o600)
            guard fd >= 0 else { throw Failure("fresh-owned-geometry-trace-required") }
            trace = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
            host.makeKeyAndOrderFront(nil)
            let observer = Timer(timeInterval: 0.5, repeats: true) { [weak self] _ in
                MainActor.assumeIsolated { self?.refreshGeometry() }
            }
            // Real NSOpenPanel.runModal must not make the operator guard stale.
            RunLoop.main.add(observer, forMode: .common)
            RunLoop.main.add(observer, forMode: .modalPanel)
            timer = observer
        }
        static func size(_ value: NSSize) -> [Double] { [Double(value.width), Double(value.height)] }
        static func rect(_ value: NSRect) -> [Double] { [Double(value.minX), Double(value.minY), Double(value.width), Double(value.height)] }
        func ownedSheets() throws -> [NSWindow] {
            guard let window else { return [] }
            var seen: Set<ObjectIdentifier> = [ObjectIdentifier(window)], found: [NSWindow] = []
            func visit(_ parent: NSWindow, depth: Int) throws {
                guard depth <= 4 else { throw Failure("owned-sheet-depth-exceeded") }
                for sheet in parent.sheets {
                    guard found.count < 4, sheet.sheetParent === parent, seen.insert(ObjectIdentifier(sheet)).inserted else { throw Failure("owned-sheet-chain-invalid") }
                    found.append(sheet); try visit(sheet, depth: depth + 1)
                }
            }
            try visit(window, depth: 0); return found
        }
        func ownedModal() throws -> NSOpenPanel? {
            guard let modal = NSApp.modalWindow else { return nil }
            let expected = stageIndex == 0 ? "Choose Knowledge source folder" : "Choose existing local encoder package"
            guard stageIndex <= 1, let panel = modal as? NSOpenPanel, panel.title == expected, panel.isVisible,
                  panel.windowNumber > 0 else { throw Failure("unexpected-owned-modal-window") }
            return panel
        }
        func geometry() throws -> [String: Any] {
            guard let window, let content = window.contentView, let hosting = hostingRead?(), !hosting.isEmpty else { throw Failure("owned-hosting-missing") }
            let snapshot = try layoutRegistry.snapshot(content: content, window: window)
            let values = snapshot.measurements
            let probes: [[String: Any]] = values.map { value in
                ["token": value.token.uuidString, "role": value.tag.role.rawValue,
                 "layoutThreads": value.tag.threads.map(\.uuidString), "threadID": value.tag.thread?.uuidString as Any? ?? NSNull(),
                 "frame": Self.rect(value.frame)]
            }
            let only = values.first
            let single = snapshot.unavailable.isEmpty && snapshot.registeredCount == 1 && values.count == 1
                && only?.tag == .single(thread.id) && (only?.frame.width ?? 0) > 0
            var handles: [[String: Any]] = [["kind": "content", "windowNumber": window.windowNumber, "title": title, "frame": Self.rect(window.frame)]]
            let sheets = try ownedSheets()
            handles += sheets.map { ["kind": "sheet", "windowNumber": $0.windowNumber, "title": $0.title,
                "parentWindowNumber": $0.sheetParent?.windowNumber ?? -1, "frame": Self.rect($0.frame)] }
            if let modal = try ownedModal() {
                handles.append(["kind": "directory-panel", "windowNumber": modal.windowNumber, "title": modal.title, "frame": Self.rect(modal.frame)])
            }
            let now = Date().timeIntervalSince1970
            return ["schemaVersion": 1, "status": "awaiting-operator", "kind": "native-knowledge-ui-geometry-v1",
                "stage": stages[stageIndex].name, "nonce": nonce, "host": hostJSON, "revision": revision,
                "windowNumber": window.windowNumber, "windowTitle": title, "windowFrame": Self.rect(window.frame),
                "contentBounds": Self.rect(content.bounds), "contentLayoutRect": Self.rect(window.contentLayoutRect),
                "minimumSize": Self.size(window.minSize), "contentMinimumSize": Self.size(window.contentMinSize), "hosting": hosting,
                "sheets": sheets.map { Self.rect($0.frame) }, "windowHandles": handles,
                "probeObservation": ["kind": "owned-SwiftUI-background-NSView", "state": single ? "single" : "pending-or-refused",
                    "registeredProbeCount": snapshot.registeredCount, "unavailable": snapshot.unavailable, "probes": probes],
                "threadID": thread.id.uuidString, "monotonicSeconds": ProcessInfo.processInfo.systemUptime,
                "sampledAt": now, "expiresAt": now + 2]
        }
        func refreshGeometry() {
            guard geometryFailure == nil, trace != nil else { return }
            do {
                try check(); revision += 1
                guard revision <= 3_200 else { throw Failure("geometry-sample-bound") }
                let sample = try geometry(), bytes = try JSONSerialization.data(withJSONObject: sample, options: [.sortedKeys])
                guard bytes.count <= 16 * 1_024, traceBytes + bytes.count + 1 <= 8 * 1_024 * 1_024 else { throw Failure("geometry-byte-bound") }
                var line = bytes; line.append(10); try trace?.write(contentsOf: line); traceBytes += line.count
                samples.append(sample); sampleHashes[revision] = NativeKnowledgeUIAcceptanceTests.sha(bytes)
                try Self.publish(bytes, to: output.appendingPathComponent("geometry-live.json"))
            } catch { geometryFailure = String(describing: error) }
        }
        func compact(_ row: [String: Any], stage: Int) -> Bool {
            guard let bounds = row["contentBounds"] as? [Double], bounds.count == 4,
                  bounds.allSatisfy(\.isFinite), abs(bounds[2] - 700) <= 1, abs(bounds[3] - 640) <= 1,
                  let observation = row["probeObservation"] as? [String: Any], observation["state"] as? String == "single",
                  let probes = observation["probes"] as? [[String: Any]], probes.count == 1,
                  probes[0]["threadID"] as? String == thread.id.uuidString,
                  let frame = probes[0]["frame"] as? [Double], frame.count == 4, frame.allSatisfy(\.isFinite),
                  frame[2] > 0, frame[3] > 0, frame[0] >= bounds[0] - 1, frame[1] >= bounds[1] - 1,
                  frame[0] + frame[2] <= bounds[0] + bounds[2] + 1, frame[1] + frame[3] <= bounds[1] + bounds[3] + 1,
                  let handles = row["windowHandles"] as? [[String: Any]], !handles.contains(where: { $0["kind"] as? String == "directory-panel" }),
                  let sheets = row["sheets"] as? [[Double]], sheets.count == (stage == 4 ? 0 : 1) else { return false }
            return true
        }
        func verifyGeometry(_ stage: Int) throws {
            guard let acceptedGeometry, let acceptedRevision = acceptedGeometry["revision"] as? Int,
                  let sampledAt = acceptedGeometry["sampledAt"] as? Double, (0...8).contains(Date().timeIntervalSince1970 - sampledAt),
                  compact(acceptedGeometry, stage: stage) else { throw Failure("actual-700x640-single-pane-and-expected-sheet-required") }
            let recent = samples.filter { $0["stage"] as? String == stages[stage].name && ($0["revision"] as? Int ?? Int.max) <= acceptedRevision }
            let stable = Array(recent.reversed().prefix { compact($0, stage: stage) }.reversed())
            guard let first = stable.first?["monotonicSeconds"] as? Double, let last = stable.last?["monotonicSeconds"] as? Double,
                  last - first >= 2 else { throw Failure("compact-geometry-not-stable-for-two-seconds") }
        }
        func publish(_ stage: Stage) throws -> (String, String, URL) {
            let challenge = UUID().uuidString.lowercased(), ack = output.appendingPathComponent("operator-\(stage.name).json")
            guard !FileManager.default.fileExists(atPath: ack.path) else { throw Failure("preseeded-operator-evidence") }
            let value: [String: Any] = ["kind": "native-knowledge-ui-v1", "status": "awaiting-operator", "stage": stage.name,
                "nonce": nonce, "challenge": challenge, "publishedAt": Date().timeIntervalSince1970,
                "stageTimeoutSeconds": stage.seconds, "overallTimeoutSeconds": 1_500, "host": hostJSON,
                "windowTitle": title, "windowNumber": window?.windowNumber ?? -1, "threadID": thread.id.uuidString,
                "sourceSHA256": sourceSHA, "executableSHA256": executableSHA, "instructions": stage.instructions,
                "operatorEvidencePath": ack.path, "requiredUIChecks": stage.checks, "modelStreams": modelStreams,
                "stateBefore": try stateJSON(), "directProductionContentView": true, "actualKnowledgeCoordinator": true,
                "declaredMetadataOnly": false, "answerPackagePath": model.sourceURL.path, "encoderPackagePath": encoderPath.path,
                "sourceFolder": sourceFolder.path, "question": expectedQuestion]
            let bytes = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .prettyPrinted])
            try Self.publish(bytes, to: output.appendingPathComponent("checkpoint.json"))
            return (challenge, NativeKnowledgeUIAcceptanceTests.sha(bytes), ack)
        }
        func awaitEvidence(_ stage: Stage, checkpoint: (String, String, URL)) async throws -> [String: Any] {
            let expires = ContinuousClock.now.advanced(by: .seconds(stage.seconds))
            while !FileManager.default.fileExists(atPath: checkpoint.2.path) {
                try check(); guard ContinuousClock.now < expires else { throw Failure("operator-stage-timeout-\(stage.name)") }
                try await Task.sleep(for: .milliseconds(100))
            }
            guard checkpoint.2.resolvingSymlinksInPath() == checkpoint.2 else { throw Failure("symlink-ACK") }
            let data = try BoundedFileReader.read(at: checkpoint.2, maximumBytes: 8 * 1_024)
            guard !data.isTruncated, let value = try JSONSerialization.jsonObject(with: data.data) as? [String: Any],
                  value["stage"] as? String == stage.name, value["nonce"] as? String == nonce,
                  value["challenge"] as? String == checkpoint.0, value["checkpointSHA256"] as? String == checkpoint.1,
                  value["uiObserved"] as? Bool == true, value["uiChecks"] as? [String: Bool] == stage.checks,
                  value["screenshotName"] as? String == stage.name + ".jpg", let screenshotSHA = value["screenshotSHA256"] as? String,
                  let observedAt = value["observedAt"] as? Double, (0...30).contains(Date().timeIntervalSince1970 - observedAt) else { throw Failure("wrong-current-operator-evidence") }
            let image = output.appendingPathComponent(stage.name + ".jpg")
            guard image == image.resolvingSymlinksInPath() else { throw Failure("symlink-screenshot") }
            let bytes = try BoundedFileReader.read(at: image, maximumBytes: 8 * 1_024 * 1_024)
            guard !bytes.isTruncated, bytes.data.count > 1_024, bytes.data.prefix(3) == Data([0xff, 0xd8, 0xff]), NativeKnowledgeUIAcceptanceTests.sha(bytes.data) == screenshotSHA,
                  let r = value["geometryRevision"] as? Int, let hash = value["geometrySHA256"] as? String, sampleHashes[r] == hash,
                  let sample = samples.first(where: { $0["revision"] as? Int == r }), sample["stage"] as? String == stage.name,
                  let sampledAt = sample["sampledAt"] as? Double, (0...5).contains(Date().timeIntervalSince1970 - sampledAt) else { throw Failure("fresh-real-JPEG-and-geometry-required") }
            acceptedGeometry = sample; return value
        }
        var hostJSON: [String: Any] { ["pid": identity.processID, "startSeconds": identity.startSeconds,
            "startMicroseconds": identity.startMicroseconds, "executable": identity.executablePath, "bundleIdentifier": identity.bundleIdentifier] }
        func cleanup() async {
            timer?.invalidate(); timer = nil
            application.requestCancellation()
            do { try trace?.synchronize(); try trace?.close() } catch { cleanupErrors.append("geometry trace: \(error)") }
            trace = nil; hostingRead = nil; layoutRegistry.close()
            do { try Self.publish(try JSONSerialization.data(withJSONObject: ["status": "closed", "nonce": nonce, "revision": revision,
                "stage": stages[stageIndex].name], options: [.sortedKeys]), to: output.appendingPathComponent("geometry-live.json")) }
            catch { cleanupErrors.append("terminal geometry: \(error)") }
            if let window {
                do {
                    if let modal = try ownedModal() { NSApp.abortModal(); modal.orderOut(nil) }
                    for sheet in try ownedSheets().reversed() { sheet.sheetParent?.endSheet(sheet); sheet.orderOut(nil) }
                } catch { cleanupErrors.append("owned presentation: \(error)") }
                window.contentView = nil; window.close()
            }
            await application.cancelAndJoin()
            do { try await owners.shutdown() } catch { cleanupErrors.append("owners: \(error)") }
            do { try store.shutdown() } catch { cleanupErrors.append("store: \(error)") }
            joined = cleanupErrors.isEmpty && owners.hasShutDown && !application.hasActiveWork && !owners.admission.hasAuxiliaryReservation
                && owners.admission.reservedBytes == 0 && (window == nil || window?.isVisible == false)
                && [owners.primary, owners.secondary].allSatisfy { $0.runtime.engine.isModelLifecycleFullyReleased
                    && !$0.runtime.runSupervisor.hasActiveRun && !$0.controller.isGenerating && $0.controller.pendingApproval == nil }
        }
        func finish(_ failure: Error?) throws {
            let passed = failure == nil && completed && joined && results.count == 6 && modelStreams == 1 && modelCitationPresent
            let value: [String: Any] = ["kind": "native-knowledge-ui-v1", "status": passed ? "passed" : "failed",
                "failure": failure.map { String(describing: $0) } ?? "", "nonce": nonce, "host": hostJSON,
                "sourceSHA256": sourceSHA, "executableSHA256": executableSHA, "stages": results,
                "cleanupJoined": joined, "cleanupErrors": cleanupErrors, "modelStreams": modelStreams,
                "secondaryModelStreams": owners.secondary.runtime.engine._generationStreamStartCountForTesting,
                "productionStoreOpened": false, "ownerWindowsClosed": false, "directProductionContentView": true,
                "actualKnowledgeCoordinator": true, "declaredMetadataOnly": false, "answerPackagePath": model.sourceURL.path,
                "encoderPackagePath": encoderPath.path, "sourceFolder": sourceFolder.path, "sourceHashes": sourceHashes,
                "answerFingerprint": loadedFingerprint as Any? ?? NSNull(), "threadID": thread.id.uuidString,
                "assistantPersistentIDBase64": assistantPersistentID?.base64EncodedString() as Any? ?? NSNull(), "rawAnswer": rawAnswer as Any? ?? NSNull(),
                "modelCitationPresent": modelCitationPresent, "retrievedSourceButtonPresent": reference?.labels.isEmpty == false,
                "pdfCitationID": pdfCitationID as Any? ?? NSNull(), "geometrySamples": samples.count, "geometryBytes": traceBytes,
                "geometryFailure": geometryFailure as Any? ?? NSNull(), "elapsedSeconds": Date().timeIntervalSince(started)]
            try Self.publishNew(try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .prettyPrinted]), to: output.appendingPathComponent("result.json"))
            try Self.publish(try JSONSerialization.data(withJSONObject: ["status": passed ? "passed" : "failed", "stage": "finished", "nonce": nonce]), to: output.appendingPathComponent("checkpoint.json"))
            guard passed else { throw Failure("native-Knowledge-UI-acceptance-failed") }
        }
        static func publish(_ data: Data, to destination: URL) throws {
            guard data.count <= 256 * 1_024 else { throw Failure("bounded-evidence-required") }
            if FileManager.default.fileExists(atPath: destination.path) { try data.write(to: destination, options: .atomic) }
            else { try publishNew(data, to: destination) }
        }
        static func publishNew(_ data: Data, to destination: URL) throws {
            guard data.count <= 256 * 1_024 else { throw Failure("bounded-evidence-required") }
            let temporary = destination.deletingLastPathComponent().appendingPathComponent(".checkpoint-\(UUID()).tmp")
            try data.write(to: temporary, options: .withoutOverwriting)
            defer { try? FileManager.default.removeItem(at: temporary) }
            try FileManager.default.linkItem(at: temporary, to: destination)
        }
        func export<T: Encodable>(_ value: T, name: String) throws { try Self.publish(try KnowledgeHash.encode(value), to: output.appendingPathComponent(name)) }
        func export(_ value: [String: Any], name: String) throws { try Self.publish(try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys]), to: output.appendingPathComponent(name)) }
    }
    private static func sha(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }
    private static func ownedOutput(_ raw: String, repo: URL) throws -> URL {
        let directory = URL(fileURLWithPath: raw, isDirectory: true).standardizedFileURL
        let campaign = repo.appendingPathComponent(".local/verification/2026-09-08/continuation192")
        guard raw.hasPrefix("/"), directory == directory.resolvingSymlinksInPath(), directory.lastPathComponent == "harness-output",
              directory.deletingLastPathComponent().deletingLastPathComponent() == campaign,
              directory.deletingLastPathComponent().lastPathComponent.range(of: "^item12-knowledge-ui[1-9][0-9]*$", options: .regularExpression) != nil,
              (try? directory.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else { throw Failure("fresh-owned-Knowledge-output-required") }
        return directory
    }
}
#endif
