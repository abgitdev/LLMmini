import AppKit
import MLXLMCommon
import SwiftUI
import XCTest
import CryptoKit
@testable import LLMini

final class ComposerRedesignTests: XCTestCase {
    func testProjectPermissionLockReasonPreservesGateForEveryInput() {
        for hasProject in [false, true] {
            for supportsAgent: Bool? in [nil, false, true] {
                for resolving in [false, true] {
                    let reason = ProjectPermissionLockReason.resolve(hasProject: hasProject,
                        supportsAgent: supportsAgent, isResolvingModel: resolving)
                    let originalDisabled = !hasProject || supportsAgent.map { !$0 } != false
                    XCTAssertEqual(reason != nil, originalDisabled,
                        "Folder=\(hasProject), Agent=\(String(describing: supportsAgent)), resolving=\(resolving)")
                    if !hasProject { XCTAssertEqual(reason, .missingProject) }
                    else if supportsAgent == nil { XCTAssertEqual(reason, resolving ? .resolvingModel : .unavailableModel) }
                    else { XCTAssertEqual(reason, supportsAgent == true ? nil : .unsupportedModel) }
                }
            }
        }
    }

    func testProjectPermissionNilModelRecoveryDoesNotChangeGatePrematurely() {
        XCTAssertEqual(ProjectPermissionLockReason.resolve(hasProject: true, supportsAgent: nil,
            isResolvingModel: true), .resolvingModel)
        XCTAssertEqual(ProjectPermissionLockReason.resolve(hasProject: true, supportsAgent: nil), .unavailableModel)
        XCTAssertEqual(ProjectPermissionLockReason.resolve(hasProject: true, supportsAgent: false), .unsupportedModel)
        XCTAssertNil(ProjectPermissionLockReason.resolve(hasProject: true, supportsAgent: true))
        XCTAssertEqual(Set(ProjectPermissionLockReason.allCases.map(\.message)).count, 4)
    }

    @MainActor
    func testPrepareBuild226NativeFixture() throws {
        guard ProcessInfo.processInfo.environment["LLMINI_BUILD226_NATIVE_FIXTURE"] == "1" else {
            throw XCTSkip("Opt in to the isolated synthetic Build226 owner diagnostic UI fixture")
        }
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let folder = repository.appendingPathComponent(".local/verification/2026-09-21/build226/native-fixture")
        guard !FileManager.default.fileExists(atPath: folder.path) else {
            return XCTFail("Refuse to overwrite a previous native fixture")
        }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        let store = try ChatStore(localStoreURL: folder.appendingPathComponent("Chats.store"))
        defer { try? store.shutdown() }
        let thread = try store.createThread(mode: .local)
        let session = try store.persistence.session(for: thread.modelContext, operation: "seed diagnostic fixture")
        try session.update(thread) { $0.title = "Build226 Diagnostics Fixture" }
        let base = Date(timeIntervalSinceNow: -60)
        for (index, stage) in ComputerAppOwnerDiagnostic.Stage.allCases.enumerated() {
            let diagnostic = ComputerAppOwnerDiagnostic(stage: stage, diagnostic: .invalidRequest)
            let message = StoredMessage(role: "tool", content: ComputerAppDiagnostic.invalidRequest.message,
                timestamp: base.addingTimeInterval(Double(index)))
            message.toolName = stage == .capabilityPreparation ? "computer_preparation" : "get_app_state"
            message.toolSummary = "Synthetic Computer fixture"
            message.toolOutcomeKindStorage = "failed"
            message.toolComputerDiagnosticStorage = diagnostic.storageToken
            try session.insert(message)
            try session.mutate([thread, message]) { message.thread = thread }
        }
        try session.save(operation: "seed owner diagnostic rows")
        let empty = try store.createThread(mode: .local)
        try store.persistence.session(for: empty.modelContext, operation: "seed Computer fixture")
            .update(empty) { $0.title = "Build226 Computer Fixture"; $0.thinkingEnabled = false }
        try store.saveLocalChanges()
        let receipt = ["synthetic": "true", "diagnosticChatID": thread.id.uuidString, "computerChatID": empty.id.uuidString]
        try JSONEncoder().encode(receipt).write(to: folder.appendingPathComponent("receipt.json"), options: .withoutOverwriting)
    }

    @MainActor
    func testPrepareBuild225NativeFixture() throws {
        guard ProcessInfo.processInfo.environment["LLMINI_BUILD225_NATIVE_FIXTURE"] == "1" else {
            throw XCTSkip("Opt in to the isolated synthetic Build225 UI fixture")
        }
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let folder = repository.appendingPathComponent(".local/verification/2026-09-21/build225/native-fixture")
        XCTAssertFalse(FileManager.default.fileExists(atPath: folder.path))
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        let store = try ChatStore(localStoreURL: folder.appendingPathComponent("Chats.store"))
        defer { try? store.shutdown() }
        let thread = try store.createThread(mode: .local)
        let session = try store.persistence.session(for: thread.modelContext, operation: "seed synthetic Build225 fixture")
        try session.update(thread) { $0.title = "Build225 Review Fixture"; $0.agentMode = true }
        let record = AgentRunRecord(kind: "agent", goal: "Synthetic diff and segment presentation",
            status: .pausedResumable, thread: thread)
        var state = AgentRuntime.AgentState(id: record.id, task: record.goal, maximumSteps: 64)
        state.currentStep = 64
        state.stopReason = .maximumSteps
        record.runtimeState = state
        try session.insert(record)
        let base = Date(timeIntervalSinceNow: -60)
        let request = StoredMessage(role: "user", content: "Synthetic UI fixture: review two saved file edits.", timestamp: base)
        try session.insert(request)
        try session.mutate([thread, request]) { request.thread = thread }
        for (index, path) in ["Sources/Greeting.swift", "README.md"].enumerated() {
            let old = index == 0 ? "let greeting = \"Hello\"\n" : nil
            let new = index == 0 ? "let greeting = \"Hello, world!\"\nprint(greeting)\n" : "# Demo\nA local example.\n"
            let row = StoredMessage(role: "tool", content: "Updated \(path)", timestamp: base.addingTimeInterval(Double(index + 1)))
            row.toolName = index == 0 ? "edit_file" : "write_file"
            row.toolSummary = "Updated \(path)"
            row.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
            row.toolRunIdentifier = UUID().uuidString.lowercased()
            row.toolTaskIdentifier = record.id.uuidString.lowercased()
            row.toolCallIdentifier = UUID().uuidString.lowercased()
            row.toolRelativePath = path
            row.toolDiffText = WorkspaceUnifiedDiff.make(relativePath: path,
                previous: old.map { Data($0.utf8) }, resulting: Data(new.utf8))
            row.toolResultingFileText = new
            row.toolResultingFileTruncated = false
            try session.insert(row)
            try session.mutate([thread, row]) { row.thread = thread }
        }
        let answer = StoredMessage(role: "assistant", content: "Two synthetic file edits are ready to review.", timestamp: base.addingTimeInterval(4))
        try session.insert(answer)
        try session.mutate([thread, answer]) { answer.thread = thread }
        try session.save(operation: "seed synthetic Build225 fixture")
        let empty = try store.createThread(mode: .local)
        try store.persistence.session(for: empty.modelContext, operation: "seed empty Build225 fixture")
            .update(empty) { $0.title = "Build225 Empty Fixture" }
        let receipt: [String: Any] = ["synthetic": true, "ownerDataCopied": false,
            "reviewChatID": thread.id.uuidString, "emptyChatID": empty.id.uuidString,
            "taskID": record.id.uuidString, "files": 2, "completedSteps": 64]
        try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
            .write(to: folder.appendingPathComponent("receipt.json"), options: .withoutOverwriting)
    }

    @MainActor
    func testPrepareBuild224OwnerTranscriptFixture() throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_BUILD224_OWNER_TRANSCRIPT"] == "1" else {
            throw XCTSkip("Opt in to the read-only exported transcript fixture")
        }
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let evidence = repository.appendingPathComponent(".local/verification/2026-09-21/build224")
        let input = try Data(contentsOf: evidence.appendingPathComponent("owner-transcript.json"))
        let digest = SHA256.hash(data: input).map { String(format: "%02x", $0) }.joined()
        guard input.count < 2 * 1_024 * 1_024, digest == env["LLMINI_BUILD224_TRANSCRIPT_SHA256"] else {
            XCTFail("Current exact exported transcript digest is required"); return
        }
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: input) as? [String: Any])
        let rows = try XCTUnwrap(json["messages"] as? [[String: Any]])
        let source = try XCTUnwrap(json["sourceChat"] as? [String: Any])
        let folder = evidence.appendingPathComponent("native-fixture")
        XCTAssertFalse(FileManager.default.fileExists(atPath: folder.path))
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        let store = try ChatStore(localStoreURL: folder.appendingPathComponent("Chats.store"))
        defer { try? store.shutdown() }
        let thread = try store.createThread(mode: .local)
        let session = try store.persistence.session(for: thread.modelContext, operation: "seed exported transcript fixture")
        try session.update(thread) { $0.title = source["ZTITLE"] as? String ?? "Owner transcript" }
        var messages: [StoredMessage] = []
        for row in rows {
            let message = StoredMessage(role: try XCTUnwrap(row["ZROLE"] as? String),
                content: try XCTUnwrap(row["ZCONTENT"] as? String),
                timestamp: Date(timeIntervalSinceReferenceDate: try XCTUnwrap(row["ZTIMESTAMP"] as? Double)))
            message.modelName = row["ZMODELNAME"] as? String
            message.toolName = row["ZTOOLNAME"] as? String
            message.toolSummary = row["ZTOOLSUMMARY"] as? String
            message.toolOutcomeKindStorage = row["ZTOOLOUTCOMEKINDSTORAGE"] as? String
            message.toolRunIdentifier = row["ZTOOLRUNIDENTIFIER"] as? String
            message.totalDurationSeconds = row["ZTOTALDURATIONSECONDS"] as? Double
            try session.insert(message)
            try session.mutate([thread, message]) { message.thread = thread }
            messages.append(message)
        }
        try session.save(operation: "seed exported transcript fixture")
        let items = ConversationTimeline.items(from: thread.sortedMessages)
        let reasoning = items.filter { $0.assistantPresentation == .thinkingOnly }
        let answers = items.filter { $0.assistantPresentation == .answerOnly }
        XCTAssertEqual(messages.count, 65)
        XCTAssertFalse(answers.isEmpty)
        XCTAssertTrue(answers.last?.message === messages.last { !$0.isUser && !$0.isTool })
        let progress = try XCTUnwrap(messages.first { $0.content.contains("Начинаю поиск. Очищаю адресную строку") })
        XCTAssertTrue(answers.contains { $0.message === progress })
        XCTAssertFalse(AssistantReasoningText.value(progress.content)
            .contains("Начинаю поиск. Очищаю адресную строку"))
        XCTAssertEqual(messages.map(\.content), rows.map { $0["ZCONTENT"] as? String ?? "" })
        let receipt: [String: Any] = ["inputSHA256": digest, "messageCount": messages.count,
            "reasoningPasses": reasoning.count,
            "visibleProseMessages": answers.count, "contentUnchanged": true,
            "fixtureChatID": thread.id.uuidString, "sourceReadOnlyExport": true]
        try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
            .write(to: folder.appendingPathComponent("receipt.json"), options: .withoutOverwriting)
    }

    @MainActor
    func testNativeAttachmentProgressBlocksSubmissionAndKeepsDraftOwnership() async throws {
        guard ProcessInfo.processInfo.environment["LLMINI_BUILD221_NATIVE_UI"] == "1" else {
            throw XCTSkip("Opt in to isolated asynchronous attachment rendering")
        }
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let output = repository.appendingPathComponent(".local/verification/2026-09-20/build221/native-attachments")
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let video = output.appendingPathComponent("metadata-only-fixture.mov")
        try Data("fixture; validator controlled by test".utf8).write(to: video)
        defer { try? FileManager.default.removeItem(at: video) }
        for dark in [true, false] {
            let draft = ComposerDraft()
            draft.text = "Проверь видео"
            let replacement = ComposerDraft()
            replacement.text = "Другой чат"
            let gate = AttachmentValidationGate()
            var submissions = 0
            func view(_ owner: ComposerDraft) -> AnyView {
                var field = PromptField(isGenerating: false, isModelLoaded: true,
                    isInputEnabled: true, disabledPlaceholder: "", supportsImages: true, supportsVideo: true,
                    attachmentsEnabled: true, maximumPromptBytes: ChatContentPolicy.maxUserPromptBytes,
                    queuedTurns: [], onSend: { _, _, _, _ in submissions += 1; return true },
                    onQueue: { _, _, _, _, _, _ in false }, onRemoveQueuedTurn: { _ in }, onStop: {}, draft: owner)
                field.attachmentValidator = { _, _, _ in await gate.wait() }
                return AnyView(field.padding(20).frame(width: 660, height: 240)
                    .background(Color(nsColor: .windowBackgroundColor))
                    .environment(\.locale, Locale(identifier: "ru"))
                    .environment(\.colorScheme, dark ? .dark : .light))
            }
            let host = NSHostingView(rootView: view(draft))
            let window = NSWindow(contentRect: .init(x: 0, y: 0, width: 660, height: 240),
                styleMask: [.titled], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.contentView = host
            window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
            window.orderFront(nil)
            defer { gate.release(); window.orderOut(nil); window.close() }
            try await Task.sleep(for: .milliseconds(150))
            func descendants(_ view: NSView) -> [NSView] {
                view.subviews.flatMap { [$0] + descendants($0) }
            }
            let editor = try XCTUnwrap(descendants(host).compactMap { $0 as? PromptEditorTextView }.first)
            editor.onDropFiles?([video])
            try await Task.sleep(for: .milliseconds(150))
            XCTAssertTrue(gate.isWaiting)
            XCTAssertTrue(draft.videos.isEmpty)
            editor.onSubmit?()
            try await Task.sleep(for: .milliseconds(50))
            XCTAssertEqual(submissions, 0, "Return must not submit a draft whose metadata is still being checked")
            host.layoutSubtreeIfNeeded()
            let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: bitmap)
            let png = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
            try png.write(to: output.appendingPathComponent(dark ? "checking-dark.png" : "checking-light.png"))
            if dark {
                host.rootView = view(replacement)
                try await Task.sleep(for: .milliseconds(150))
            }
            gate.release()
            try await Task.sleep(for: .milliseconds(150))
            XCTAssertEqual(draft.videos, dark ? [] : [video])
            XCTAssertTrue(replacement.videos.isEmpty)
            XCTAssertEqual(draft.text, "Проверь видео")
        }
    }

    @MainActor
    func testComposerFitsOneLineThenGrowsCapsAndShrinks() {
        func height(_ text: String, width: CGFloat = 600) -> CGFloat {
            PromptEditorMetrics.height(for: text, width: width, maximumHeight: PromptEditorMetrics.maximumHeight)
        }
        let controlsAndPadding: CGFloat = 32 + 8 + 24
        let empty = height("")
        let single = height("A short request")
        XCTAssertTrue((80...96).contains(empty + controlsAndPadding))
        XCTAssertTrue((80...96).contains(single + controlsAndPadding))
        XCTAssertGreaterThan(height("First line\nSecond line"), single)
        XCTAssertGreaterThan(height("A short request\n"), single, "A trailing newline needs a visible insertion line")
        let long = String(repeating: "A line of this draft.\n", count: 80)
        XCTAssertEqual(height(long), PromptEditorMetrics.maximumHeight)
        XCTAssertTrue((160...180).contains(height(long) + controlsAndPadding))
        XCTAssertEqual(height("A short request"), single, "Deleting a long draft restores its compact height")
        let wrapped = String(repeating: "Words that wrap naturally. ", count: 5)
        XCTAssertGreaterThan(height(wrapped, width: 260), height(wrapped, width: 800))
    }

    @MainActor
    func testComposerWidthProbesStayBoundedWithoutChangingDraft() {
        let text = "Unicode 🧰 e\u{301}\n" + String(repeating: "A long pasted paragraph. ", count: 4_000)
        for width in [CGFloat.zero, -1, .nan, .infinity, 1, 280, 800] {
            let height = PromptEditorMetrics.height(for: text, width: width, maximumHeight: 68)
            XCTAssertTrue(height.isFinite)
            XCTAssertGreaterThanOrEqual(height, PromptEditorMetrics.minimumHeight)
            XCTAssertLessThanOrEqual(height, 68)
        }
        XCTAssertTrue(text.hasPrefix("Unicode 🧰 e\u{301}\n"))
        XCTAssertTrue(text.hasSuffix("A long pasted paragraph. "))
    }

    @MainActor
    func testNativeComposerRetainsPlainTextScrollingAndKeyboardBehavior() throws {
        let scroll = PromptEditorScrollView()
        scroll.frame = NSRect(x: 0, y: 0, width: 320, height: 108)
        let editor = scroll.editor
        // Keys reach the editor as they do when the user types: it is the
        // first responder of its window. The window is never put on screen.
        let window = N30OffscreenWindow.make(width: 320, height: 108)
        window.contentView = scroll
        defer { window.contentView = nil; window.close() }
        XCTAssertTrue(window.makeFirstResponder(editor))
        XCTAssertFalse(editor.isRichText)
        XCTAssertFalse(editor.importsGraphics)
        XCTAssertTrue(editor.allowsUndo)
        XCTAssertFalse(scroll.hasHorizontalScroller)
        XCTAssertTrue(scroll.hasVerticalScroller)
        XCTAssertEqual(scroll.scrollerStyle, .overlay)
        XCTAssertEqual(editor.font?.pointSize, 14)
        XCTAssertEqual(editor.defaultParagraphStyle?.lineSpacing, 3)
        XCTAssertEqual(editor.accessibilityIdentifier(), "composer.editor")

        var submissions = 0
        editor.onSubmit = { submissions += 1 }
        editor.string = "Keep this draft"
        editor.setSelectedRange(NSRange(location: (editor.string as NSString).length, length: 0))
        editor.keyDown(with: try keyEvent(modifiers: []))
        XCTAssertEqual(submissions, 1)
        XCTAssertEqual(editor.string, "Keep this draft")
        editor.keyDown(with: try keyEvent(modifiers: [.shift]))
        XCTAssertEqual(submissions, 1)
        XCTAssertEqual(editor.string, "Keep this draft\n")

        // Multiline insertion follows NSTextView's normal edit path rather
        // than treating pasted line endings as submission keystrokes.
        editor.insertText("Pasted first\nPasted second 🧰", replacementRange: editor.selectedRange())
        XCTAssertEqual(submissions, 1)
        XCTAssertTrue(editor.string.hasSuffix("\nPasted first\nPasted second 🧰"))

        editor.string = String(repeating: "A scrolling line\n", count: 40)
        scroll.needsLayout = true
        scroll.layoutSubtreeIfNeeded()
        XCTAssertGreaterThan(editor.frame.height, scroll.contentSize.height)
        editor.string = "Short again"
        scroll.needsLayout = true
        scroll.layoutSubtreeIfNeeded()
        XCTAssertEqual(editor.frame.height, scroll.contentSize.height, accuracy: 1)
    }

    @MainActor
    func testNativeComposerUndoStaysWithinItsDraftAndClearsAfterSubmission() throws {
        let first = PromptEditorScrollView().editor
        let second = PromptEditorScrollView().editor
        let undo = try XCTUnwrap(first.undoManager)
        XCTAssertFalse(undo === second.undoManager)
        first.applyDraftText("Initial")
        first.setSelectedRange(NSRange(location: 7, length: 0))
        undo.beginUndoGrouping()
        first.insertText(" draft 🧰", replacementRange: first.selectedRange())
        first.breakUndoCoalescing()
        undo.endUndoGrouping()
        XCTAssertEqual(first.string, "Initial draft 🧰")
        XCTAssertTrue(undo.canUndo)
        first.applyDraftText(first.string)
        XCTAssertTrue(undo.canUndo, "Normal binding echoes preserve typing undo")
        undo.undo()
        XCTAssertEqual(first.string, "Initial")
        XCTAssertEqual(second.string, "")
        first.applyDraftText("")
        XCTAssertEqual(first.selectedRange(), NSRange(location: 0, length: 0))
        XCTAssertFalse(undo.canUndo, "A submitted or externally replaced draft cannot replay stale edit ranges")
        XCTAssertFalse(undo.canRedo)
    }

    @MainActor
    func testApprovalInstructionEditorSharesReturnAndShiftReturnBehavior() throws {
        var instruction = "Read the existing file instead 🧰"
        var sent: [String] = []
        let view = GrowingPromptEditor(
            text: Binding(get: { instruction }, set: { instruction = $0 }),
            isFocused: .constant(false),
            isEnabled: true,
            maximumHeight: 68,
            accessibilityLabel: "Instruction",
            accessibilityHint: "",
            onSubmit: { sent.append(instruction) },
            accessibilityIdentifier: "approval.instruction"
        )
        let host = NSHostingView(rootView: view.frame(width: 400))
        // Keys reach the editor as they do when the user types: it is the
        // first responder of its window. The window is never put on screen.
        let window = N30OffscreenWindow.make(width: 400, height: 80)
        window.contentView = host
        defer { window.contentView = nil; window.close() }
        host.layoutSubtreeIfNeeded()
        func descendants(_ view: NSView) -> [NSView] {
            view.subviews.flatMap { [$0] + descendants($0) }
        }
        let editor = try XCTUnwrap(descendants(host).compactMap { $0 as? PromptEditorTextView }.first)
        XCTAssertTrue(window.makeFirstResponder(editor))
        XCTAssertEqual(editor.accessibilityIdentifier(), "approval.instruction")
        editor.setSelectedRange(NSRange(location: (instruction as NSString).length, length: 0))
        editor.keyDown(with: try keyEvent(modifiers: []))
        XCTAssertEqual(sent, ["Read the existing file instead 🧰"])
        editor.keyDown(with: try keyEvent(modifiers: [.shift]))
        XCTAssertEqual(sent.count, 1)
        XCTAssertEqual(instruction, "Read the existing file instead 🧰\n")
        editor.keyDown(with: try keyEvent(modifiers: []))
        XCTAssertEqual(sent.last, instruction)
    }

    func testDeclinedToolDetailRetainsExactInstructionBeyondTheVisiblePreview() {
        let instruction = "  Read the existing file instead.\n"
            + String(repeating: "Keep this exact user text 🧰.\n", count: 1_000)
            + "Leave the file unchanged.  "
        let denial = "Permission denied. The command was not executed."
        let display = ToolResultDisplay.make(toolName: TerminalToolbox.toolName,
            content: denial, diff: nil, userInstruction: instruction)
        XCTAssertTrue(display.text.hasPrefix(denial))
        XCTAssertTrue(display.text.hasSuffix(instruction))
        XCTAssertEqual(display.text.components(separatedBy: instruction).count, 2)
        XCTAssertEqual(display.styling, .plain)
        let preview = ToolResultRenderPolicy.preview(display.text)
        XCTAssertTrue(preview.isTruncated)
        XCTAssertTrue(preview.text.hasPrefix(denial))
        XCTAssertTrue(preview.text.hasSuffix("Leave the file unchanged.  "))
    }

    @MainActor
    private func keyEvent(modifiers: NSEvent.ModifierFlags) throws -> NSEvent {
        try XCTUnwrap(NSEvent.keyEvent(
            with: .keyDown,
            location: .zero,
            modifierFlags: modifiers,
            timestamp: 0,
            windowNumber: 0,
            context: nil,
            characters: "\r",
            charactersIgnoringModifiers: "\r",
            isARepeat: false,
            keyCode: 36
        ))
    }

    @MainActor
    func testAgentPassesKeepReasoningInterleavedWithoutLosingEvidence() throws {
        let user = StoredMessage(role: "user", content: "Inspect the project")
        let first = StoredMessage(role: "assistant", content: "<think>Find the entry point.</think>")
        let second = StoredMessage(role: "assistant", content: "<think>Check the rules.</think>")
        let final = StoredMessage(role: "assistant", content: "<think>Compare the evidence.</think>The project has two targets.")
        let read = StoredMessage(role: "tool", content: "Actual file contents")
        read.toolName = "read_file"
        let messages = [user, first, read, second, final]
        let original = messages.map(\.content)

        let items = ConversationTimeline.items(from: messages)
        let reasoning = items.filter { $0.assistantPresentation == .thinkingOnly }
        XCTAssertEqual(reasoning.count, 3)
        XCTAssertEqual(reasoning.flatMap(\.reasoningMessages).map(ObjectIdentifier.init), [first, second, final].map(ObjectIdentifier.init))
        XCTAssertEqual(items.map(\.message).map(ObjectIdentifier.init),
                       [user, first, read, second, final, final].map(ObjectIdentifier.init))
        XCTAssertEqual(items.filter { $0.assistantPresentation == .answerOnly }.map(\.message.content), [final.content])
        XCTAssertTrue(items.contains { $0.message === read })
        XCTAssertEqual(messages.map(\.content), original, "Presentation must never rewrite stored history")
    }

    @MainActor
    func testAnswerDisclosureIdentitySurvivesFirstToolAndReasoningSplit() throws {
        let user = StoredMessage(role: "user", content: "Inspect")
        let assistant = StoredMessage(role: "assistant", content: "Working notes")
        let initial = try XCTUnwrap(ConversationTimeline.items(from: [user, assistant]).last)
        assistant.content = "<think>Read the source.</think>Working notes"
        let read = StoredMessage(role: "tool", content: "Source contents")
        read.toolName = "read_file"
        let split = ConversationTimeline.items(from: [user, assistant, read])
        let answer = try XCTUnwrap(split.first { $0.assistantPresentation == .answerOnly })
        let reasoning = try XCTUnwrap(split.first { $0.assistantPresentation == .thinkingOnly })
        XCTAssertEqual(answer.id, initial.id, "Inserting the first tool must not recreate the prose row")
        XCTAssertNotEqual(reasoning.id, answer.id, "Reasoning and answer need separate disclosure state")
        XCTAssertEqual(Set(split.map(\.id)).count, split.count)
    }

    @MainActor
    func testTimelineRowIDsSurviveNewPassesAndStreamingContent() throws {
        let user = StoredMessage(role: "user", content: "Edit")
        let first = StoredMessage(role: "assistant", content: "<think>Inspect.</think>")
        let edit = StoredMessage(role: "tool", content: "First edit")
        edit.toolName = "edit_file"
        let before = ConversationTimeline.items(from: [user, first, edit])
        let beforeReasoning = try XCTUnwrap(before.first { $0.assistantPresentation == .thinkingOnly })
        let beforeEdits = try XCTUnwrap(before.first { !$0.toolMessages.isEmpty })
        let second = StoredMessage(role: "assistant", content: "<think>Verify.</think>Done")
        let write = StoredMessage(role: "tool", content: "Second edit")
        write.toolName = "write_file"
        let messages = [user, first, edit, second, write]
        let after = ConversationTimeline.items(from: messages)
        let afterReasoning = try XCTUnwrap(after.first { $0.assistantPresentation == .thinkingOnly })
        let afterEdits = try XCTUnwrap(after.first { !$0.toolMessages.isEmpty })
        XCTAssertEqual(afterReasoning.id, beforeReasoning.id)
        XCTAssertEqual(afterReasoning.reasoningMessages.map(ObjectIdentifier.init), [ObjectIdentifier(first)])
        XCTAssertEqual(after.filter { $0.assistantPresentation == .thinkingOnly }.count, 2)
        XCTAssertEqual(afterEdits.id, beforeEdits.id)
        XCTAssertEqual(afterEdits.toolMessages.map(ObjectIdentifier.init), [ObjectIdentifier(edit)])
        XCTAssertEqual(after.filter { $0.message.isTool }.map(\.message).map(ObjectIdentifier.init),
                       [edit, write].map(ObjectIdentifier.init))

        second.content += " with more streamed detail."
        write.content += "\nAdditional tool output"
        XCTAssertEqual(ConversationTimeline.turns(from: messages).map(\.id), [ObjectIdentifier(user)])
        XCTAssertEqual(ConversationTimeline.items(from: messages).map(\.id), after.map(\.id),
                       "Streaming content must not reset the live disclosure's identity")
    }

    @MainActor
    func testEmptyCurrentPassRemainsAvailableForLiveActivity() {
        let user = StoredMessage(role: "user", content: "Continue")
        let first = StoredMessage(role: "assistant", content: "<think>Read the source.</think>")
        let read = StoredMessage(role: "tool", content: "Source")
        read.toolName = "read_file"
        let pending = StoredMessage(role: "assistant", content: "")
        let items = ConversationTimeline.items(from: [user, first, read, pending])
        XCTAssertEqual(items.filter { $0.assistantPresentation == .answerOnly }.count, 1)
        XCTAssertTrue(items.last?.message === pending)
    }

    @MainActor
    func testReasoningAndProseStaySeparateWithinTheirTurn() {
        let firstUser = StoredMessage(role: "user", content: "Inspect")
        let progress = StoredMessage(role: "assistant", content: "<think>Inspect.</think>I found a missing setting.")
        let read = StoredMessage(role: "tool", content: "Setting absent")
        read.toolName = "read_file"
        let answer = StoredMessage(role: "assistant", content: "<think>Explain.</think>Add the setting here.")
        let nextUser = StoredMessage(role: "user", content: "Why?")
        let nextAnswer = StoredMessage(role: "assistant", content: "<think>Explain the reason.</think>It controls loading.")
        let turns = ConversationTimeline.turns(from: [firstUser, progress, read, answer, nextUser, nextAnswer])
        XCTAssertEqual(turns.count, 2)
        XCTAssertEqual(turns[0].items.filter { $0.assistantPresentation == .answerOnly }.map(\.message.content), [progress.content, answer.content])
        XCTAssertEqual(turns[0].items.flatMap(\.reasoningMessages).map(ObjectIdentifier.init), [progress, answer].map(ObjectIdentifier.init))
        XCTAssertEqual(AssistantReasoningText.value(progress.content), "Inspect.")
        XCTAssertTrue(turns[1].items.last?.message === nextAnswer)
    }

    @MainActor
    func testUntaggedComputerProgressRemainsVisibleAsProseAfterCompletion() throws {
        let user = StoredMessage(role: "user", content: "Research")
        let progress = StoredMessage(role: "assistant", content: "Начинаю поиск. Очищаю адресную строку.")
        let tool = StoredMessage(role: "tool", content: "observed")
        tool.toolName = "get_app_state"
        let answer = StoredMessage(role: "assistant", content: "Result with sources")
        let messages = [user, progress, tool, answer]
        let original = messages.map(\.content)
        let items = ConversationTimeline.items(from: messages)
        XCTAssertFalse(items.contains { $0.assistantPresentation == .thinkingOnly })
        XCTAssertEqual(AssistantReasoningText.value(progress.content), "")
        XCTAssertEqual(items.filter { $0.assistantPresentation == .answerOnly }.map(\.message.content), [progress.content, answer.content])
        XCTAssertFalse(AgentUXPresentationPolicy.initiallyExpanded(.reasoning))
        XCTAssertEqual(messages.map(\.content), original)
        let ordinary = ConversationTimeline.items(from: [user, progress, answer])
        XCTAssertEqual(ordinary.map(\.message.content), [user.content, progress.content, answer.content])
    }

    @MainActor
    func testThinkingOffProseBeforeToolsNeverBecomesReasoning() {
        let thread = ChatThread()
        thread.thinkingEnabled = false
        thread.reasoningStrength = .none
        let user = StoredMessage(role: "user", content: "Build a calculator")
        let first = StoredMessage(role: "assistant", content: "I'll build the macOS calculator app. First, let me create Package.swift:")
        let write = StoredMessage(role: "tool", content: "Created Package.swift")
        write.toolName = "write_file"
        let second = StoredMessage(role: "assistant", content: "Now create Calculator.swift with the logic:")
        thread.messages = [user, first, write, second]
        for message in thread.messages { message.thread = thread }
        let items = ConversationTimeline.items(from: [user, first, write, second])
        XCTAssertFalse(items.contains { $0.assistantPresentation == .thinkingOnly })
        XCTAssertEqual(items.filter { $0.assistantPresentation == .answerOnly }.map(\.message.content),
                       [first.content, second.content])
        XCTAssertEqual(AssistantReasoningText.value(first.content), "")

        // Classification follows the actual parser output, even if the
        // saved toggle differs from the mode used for an earlier pass.
        first.content = "<think>Inspect the package.</think>I'll create Package.swift."
        let thinkingItems = ConversationTimeline.items(from: [user, first, write, second])
        XCTAssertEqual(thinkingItems.filter { $0.assistantPresentation == .thinkingOnly }.count, 1)
        XCTAssertEqual(AssistantReasoningText.value(first.content), "Inspect the package.")
    }

    @MainActor
    func testWorkTraceGroupsOnlyTheStepsBetweenVisibleProse() throws {
        let user = StoredMessage(role: "user", content: "Build")
        let prose = ["Starting.", "Now verify.", "Finished."].map { StoredMessage(role: "assistant", content: $0) }
        let tools = (0..<4).map { index in
            let tool = StoredMessage(role: "tool", content: "Result \(index)")
            tool.toolName = "read_file"
            return tool
        }
        let reasoning = StoredMessage(role: "assistant", content: "<think>Check the result.</think>")
        let messages = [user, prose[0], tools[0], tools[1], reasoning, tools[2], prose[1], tools[3], prose[2]]
        let items = ConversationTimeline.items(from: messages)
        let folds = WorkTracePresentationPolicy.folds(items: items, isLive: false)
        XCTAssertEqual(folds.map(\.stepCount), [3, 1])
        XCTAssertEqual(folds.map(\.containsReasoning), [true, false])
        XCTAssertTrue(folds.allSatisfy { !$0.isExpanded })
        XCTAssertEqual(folds.map(\.summary), ["Reasoned, called 3 tools", "Called 1 tool"])
        let hidden = folds.reduce(into: Set<ConversationTimelineItem.ID>()) { $0.formUnion($1.hiddenItemIDs) }
        XCTAssertEqual(items.filter { !hidden.contains($0.id) }.map(\.message).map(ObjectIdentifier.init),
                       [user].map(ObjectIdentifier.init) + prose.map(ObjectIdentifier.init))
        let first = try XCTUnwrap(folds.first)
        let opened = WorkTracePresentationPolicy.folds(items: items, isLive: false, expandedGroupIDs: [first.id])
        XCTAssertTrue(opened[0].hiddenItemIDs.isEmpty)
        XCTAssertFalse(opened[1].hiddenItemIDs.isEmpty)
        XCTAssertEqual(items.filter { first.itemIDs.contains($0.id) }.map(\.message).map(ObjectIdentifier.init),
                       [tools[0], tools[1], reasoning, tools[2]].map(ObjectIdentifier.init))
    }

    @MainActor
    func testWorkTraceKeepsCurrentGroupOpenUntilProseOrCompletion() throws {
        let user = StoredMessage(role: "user", content: "Inspect")
        let reasoning = StoredMessage(role: "assistant", content: "<think>Inspect.</think>")
        let read = StoredMessage(role: "tool", content: "Source")
        read.toolName = "read_file"
        let pending = StoredMessage(role: "assistant", content: "")
        var items = ConversationTimeline.items(from: [user, reasoning, read, pending])
        let live = try XCTUnwrap(WorkTracePresentationPolicy.folds(items: items, isLive: true).first)
        XCTAssertTrue(live.isLive)
        XCTAssertTrue(live.isExpanded)
        XCTAssertTrue(live.hiddenItemIDs.isEmpty)
        let finished = try XCTUnwrap(WorkTracePresentationPolicy.folds(items: items, isLive: false).first)
        XCTAssertFalse(finished.isExpanded)
        XCTAssertEqual(finished.stepCount, 1, "Even a single tool folds at completion")

        pending.content = "The file needs an edit."
        items = ConversationTimeline.items(from: [user, reasoning, read, pending])
        let prior = try XCTUnwrap(WorkTracePresentationPolicy.folds(items: items, isLive: true).first)
        XCTAssertEqual(prior.id, live.id)
        XCTAssertFalse(prior.isLive)
        XCTAssertFalse(prior.isExpanded)
        let edit = StoredMessage(role: "tool", content: "Saved")
        edit.toolName = "edit_file"
        items = ConversationTimeline.items(from: [user, reasoning, read, pending, edit])
        let groups = WorkTracePresentationPolicy.folds(items: items, isLive: true)
        XCTAssertEqual(groups.map(\.isExpanded), [false, true])
        XCTAssertEqual(groups.map(\.stepCount), [1, 1])
    }

    @MainActor
    func testSingleReasoningGroupUsesItsOwnDisclosure() throws {
        let user = StoredMessage(role: "user", content: "Inspect")
        let reason = StoredMessage(role: "assistant", content: "<think>Inspect first.</think>Here is the plan.")
        let tool = StoredMessage(role: "tool", content: "Source")
        tool.toolName = "read_file"
        let items = ConversationTimeline.items(from: [user, reason, tool])
        let groups = WorkTracePresentationPolicy.folds(items: items, isLive: false)
        XCTAssertEqual(groups.count, 2)
        XCTAssertTrue(groups[0].isStandaloneReasoning)
        XCTAssertFalse(groups[0].isExpanded)
        XCTAssertFalse(groups[1].isStandaloneReasoning)
        let opened = WorkTracePresentationPolicy.folds(items: items, isLive: false,
            expandedGroupIDs: [groups[0].id])
        XCTAssertTrue(opened[0].isExpanded)
    }

    @MainActor
    func testWorkTraceNeverCountsAppOwnedSummariesAsCalls() {
        let user = StoredMessage(role: "user", content: "Inspect")
        let tool = StoredMessage(role: "tool", content: "Contents")
        tool.toolName = "read_file"
        let completed = StoredMessage(role: "tool", content: "Finished")
        completed.toolName = "agent_completed"
        let items = ConversationTimeline.items(from: [user, tool, completed])
        let folds = WorkTracePresentationPolicy.folds(items: items, isLive: false)
        XCTAssertEqual(folds.map(\.stepCount), [1])
        XCTAssertFalse(folds.contains { $0.itemIDs.contains(items.last!.id) })
        for name in WorkTracePresentationPolicy.unfoldedToolNames {
            completed.toolName = name
            let rows = ConversationTimeline.items(from: [user, tool, completed])
            let groups = WorkTracePresentationPolicy.folds(items: rows, isLive: false)
            XCTAssertEqual(groups.map(\.stepCount), [1], name)
            XCTAssertFalse(groups.contains { $0.itemIDs.contains(rows.last!.id) }, name)
        }
    }
}

@MainActor
private final class AttachmentValidationGate {
    private var continuation: CheckedContinuation<String?, Never>?
    var isWaiting: Bool { continuation != nil }
    func wait() async -> String? {
        await withCheckedContinuation { continuation = $0 }
    }
    func release() {
        continuation?.resume(returning: nil)
        continuation = nil
    }
}

extension ComposerRedesignTests {
    @MainActor
    func testBuild293PlansBelongToInitiatingTurnAcrossSteeringAndRepeatedPrompts() {
        let first = StoredMessage(role: "user", content: "Build the calculator", timestamp: Date(timeIntervalSince1970: 100))
        let a = StoredMessage(role: "assistant", content: "Working", timestamp: first.timestamp.addingTimeInterval(1))
        let correction = StoredMessage(role: "user", content: "Keep working", timestamp: first.timestamp.addingTimeInterval(2))
        let continued = StoredMessage(role: "assistant", content: "Finished", timestamp: first.timestamp.addingTimeInterval(3))
        let second = StoredMessage(role: "user", content: "Build the calculator", timestamp: first.timestamp.addingTimeInterval(100))
        let b = StoredMessage(role: "assistant", content: "Second result", timestamp: second.timestamp.addingTimeInterval(1))
        let runA = AgentRunRecord(kind: "agent", goal: first.content, status: .completed)
        runA.createdAt = first.timestamp.addingTimeInterval(-0.01)
        let runB = AgentRunRecord(kind: "agent", goal: second.content, status: .pausedByUser)
        runB.createdAt = second.timestamp.addingTimeInterval(-0.01)
        a.toolRunIdentifier = runA.id.uuidString.lowercased(); continued.toolRunIdentifier = a.toolRunIdentifier
        b.toolRunIdentifier = runB.id.uuidString.lowercased()
        let turns = ConversationTimeline.turns(from: [first,a,correction,continued,second,b])
        XCTAssertEqual(ConversationTurnRunOwnership.owner(of: runA, in: turns), ObjectIdentifier(first))
        XCTAssertEqual(ConversationTurnRunOwnership.owner(of: runB, in: turns), ObjectIdentifier(second))
        let withoutEmptyFirstAssistant = ConversationTimeline.turns(from: [first,correction,continued,second,b])
        XCTAssertEqual(ConversationTurnRunOwnership.owner(of: runA, in: withoutEmptyFirstAssistant), ObjectIdentifier(first))
        XCTAssertNotEqual(ConversationTurnRunOwnership.owner(of: runA, in: turns), ObjectIdentifier(correction))
        let orphan = AgentRunRecord(kind: "agent", goal: first.content, status: .failed)
        orphan.createdAt = first.timestamp
        XCTAssertNil(ConversationTurnRunOwnership.owner(of: orphan, in: turns), "A pre-transcript orphan must not borrow an identical later prompt")
    }
}

@MainActor
final class PortraitWindowLayoutTests: XCTestCase {
    private struct Catalog: ModelCatalogScanning {
        let model: DiscoveredModel
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: [model]) }
    }

    private var snapshotPhase: String? { ProcessInfo.processInfo.environment["LLMINI_N20_SNAPSHOTS"] }
    private var verifiesLayout: Bool { snapshotPhase != "before" }
    private let projectName = "Superposition Laboratory Python Examples"

    func testRoutedPickerFitsInEnglishAndRussian() async throws {
        let store = try ChatStore(unavailableReason: "Portrait picker fixture")
        let thread = try store.createThread(mode: .temporary)
        thread.agentMode = true
        thread.thinkingEnabled = true
        thread.reasoningStrength = .medium
        let root = TestFixtureDirectory.root
        let model = DiscoveredModel(name: "Qwen Reasoning — A Very Long Model Package Name — MLX", inspection: .init(
            canonicalURL: root.appendingPathComponent("portrait-model"), format: .mlxSafetensors,
            architecture: "qwen3_5_text", kind: .llm,
            capabilities: .init(contextWindow: 131_072, toolCalling: .declared, thinkingControl: .declared,
                reasoningEffortControl: .declared, reasoningStrengths: [.low, .medium, .high]),
            weightLayout: .single("model.safetensors"), sizeBytes: 80_000_000, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(model: model))
        await library.scan()
        let skills = AppSkillLibrary(rootURL: root.appendingPathComponent("portrait-skills"))
        let personas = AppPersonaLibrary(storageRootURL: root.appendingPathComponent("portrait-personas"), mutationAllowed: { false })
        let owners = try DualModelRuntimeOwners(store: store, appSkillLibrary: skills, appPersonaLibrary: personas,
            sharedMemoryStore: PersistentMemoryStore())
        let routing = ChatModelRouting(owners: owners, store: store)
        try routing.select(model, use: .single, for: thread)
        let lane = try routing.lane(for: routing.route(for: thread, library: library))
        lane.runtime.engine._installLoadedMetadataForTesting(model, tokensPerSecond: 25, simulatesLoadedContainer: true)
        for language in ["en", "ru"] {
            let pane = ModelPickerPanel(thread: thread, isGenerating: false, selectedModel: model,
                onOpenKnowledge: {}, onOpenLibrary: {})
                .environment(library).environment(lane.runtime).environment(store)
                .environment(\.chatModelRouting, routing)
            let host = Host(pane, width: 360, height: 575, language: language)
            defer { host.close() }
            host.layout()
            try snapshot(host, "picker-\(language)")
            if verifiesLayout {
                XCTAssertLessThanOrEqual(host.view.fittingSize.width, 361)
                // D3: one Thinking menu ("Low · 4K per step"); the separate
                // Reasoning limit picker is gone from the panel.
                try host.inside("model-thinking")
                try host.inside("model-picker-panel")
                host.checkHorizontalDescendants()
            }
        }
    }

    func testGeneratingComposerKeepsEditorSendStopAndProjectInside() throws {
        let store = try ChatStore(unavailableReason: "Portrait composer fixture")
        let thread = try store.createThread(mode: .temporary)
        thread.agentMode = true
        let project = TestFixtureDirectory.root.appendingPathComponent("controls").appendingPathComponent(projectName)
        try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
        thread.projectPath = project.path
        for language in ["en", "ru"] {
            for width: CGFloat in [300, 340, 480, 560, 760] {
                let draft = ComposerDraft()
                draft.text = "Inspect the preview."
                var field = PromptField(isGenerating: true, isModelLoaded: true, isInputEnabled: true,
                    disabledPlaceholder: "", supportsImages: true, supportsVideo: true, attachmentsEnabled: true,
                    maximumPromptBytes: ChatContentPolicy.maxUserPromptBytes, queuedTurns: [],
                    onSend: { _, _, _, _ in true }, onQueue: { _, _, _, _, _, _ in true },
                    onRemoveQueuedTurn: { _ in }, onStop: {}, draft: draft)
                field.canSteerCurrentRun = true
                field.contextMeter = .init(usedTokens: 29_380, contextLimit: 131_072)
                field.contextControls = AnyView(ProjectControl(thread: thread, isGenerating: true,
                    projectRebindRequest: .constant(nil), showsConnectedApp: true))
                let host = Host(field.environment(RuntimeCoordinator())
                    .environment(ModelLibrary(rootPaths: [], persistRootPaths: false)).environment(store),
                    width: width, height: 200, language: language)
                defer { host.close() }
                host.layout()
                guard verifiesLayout else { continue }
                for id in ["composer", "composer-send", "composer-stop", "project-select"] { try host.inside(id) }
                let editor = try XCTUnwrap(host.views.compactMap { $0 as? PromptEditorTextView }.first)
                XCTAssertTrue(editor.isEditable)
                let original = draft.text
                editor.insertText("!", replacementRange: NSRange(location: (original as NSString).length, length: 0))
                XCTAssertEqual(draft.text, original + "!")
                host.checkInside(host.view.convert(editor.visibleRect, from: editor))
            }
        }
    }

    func testStreamingPreviewLeavesComposerInsideItsPane() async throws {
        let store = try ChatStore(unavailableReason: "Portrait native preview fixture")
        let thread = try store.createThread(mode: .temporary)
        thread.title = "Streaming file preview"
        thread.agentMode = true
        thread.projectContextEnabled = true
        let root = TestFixtureDirectory.root
        let project = root.appendingPathComponent(projectName)
        try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
        thread.projectPath = project.path
        let status = ProjectFolderSelection.status(project.path, publishesPresentation: false)
        XCTAssertNotNil(status.path)
        ProjectFolderPresentation.shared.replaceFromAdmission(project.path, status: status)
        let runtime = RuntimeCoordinator()
        let controller = ChatController()
        controller.activeThreadReference = try store.persistence.reference(to: thread, operation: "Portrait geometry")
        controller.isGenerating = true
        controller.runActivity = .init(state: .preparingToolCall, startedAt: Date(), lastToolActivityAt: Date(),
            step: 1, maximumSteps: 16, tasks: [], planStepsSinceUpdate: 0)
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false)
        library.composerDraft(for: thread.id).text = "Continue the example."
        runtime.engine.beginContextInspection(runID: UUID(), threadID: thread.id)
        runtime.engine._installMLXFullHistoryTestingRuntime { _, _, _ in AsyncThrowingStream { $0.finish() } }
        _ = try await runtime.engine.fullHistoryAgentPassStream(system: "", messages: [.user("Preview")],
            tools: [], parameters: .init(), thinkingEnabled: false)
        let progress = try XCTUnwrap(runtime.engine.agentActivityReader(for: thread.id)).tokens
        progress.recordToken(decoded: #"<tool_call>{"name":"write_file","arguments":{"path":"Sources/Example.swift","content":""#
            + String(repeating: #"    print(\"A preview line\")\n"#, count: 14))
        progress.flushTargetParserForTesting()
        XCTAssertNotNil(progress.snapshot.filePreview)
        let skills = AppSkillLibrary(rootURL: root.appendingPathComponent("portrait-skills"))
        let personas = AppPersonaLibrary(storageRootURL: root.appendingPathComponent("portrait-personas"),
            mutationAllowed: { false })
        let defaults = UserDefaults.standard
        let prior = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
        defaults.setVolatileDomain(prior.merging([StreamedFilePreviewPresentation.visibilityKey: true]) { _, new in new },
            forName: UserDefaults.argumentDomain)
        defer { defaults.setVolatileDomain(prior, forName: UserDefaults.argumentDomain) }
        do {
            for language in ["en", "ru"] {
                for (width, sidebar, inspector): (CGFloat, Bool, Bool) in [
                    (700, false, false), (560, false, false), (760, false, true),
                    (700, true, true), (560, true, true),
                ] {
                    let registry = NativeFixtureLayoutRegistry()
                    defer { registry.close() }
                    let content = ContentView(chatController: controller, applicationDelegate: ApplicationDelegate(),
                        fixtureSelectedThreads: [thread], fixtureSidebarVisible: sidebar, fixtureInspectorVisible: inspector,
                        fixtureLayoutRegistry: registry)
                        .environment(runtime).environment(library).environment(store)
                        .environment(skills).environment(personas)
                    let host = Host(content, width: width, height: 1200, language: language)
                    defer { host.close() }
                    try registry.bind(content: host.view, window: host.window)
                    try await host.settle()
                    if !sidebar && !inspector { try snapshot(host, "preview-\(Int(width))-\(language)") }
                    let composer = try host.frame("composer")
                    let preview = host.views.compactMap { $0 as? WorkspaceFileScrollView }.first
                    if !verifiesLayout { XCTAssertNotNil(preview); continue }
                    host.checkInside(composer)
                    let pane = try XCTUnwrap(registry.snapshot(content: host.view, window: host.window)
                        .measurements.first { $0.tag == .single(thread.id) })
                    XCTAssertTrue(pane.frame.insetBy(dx: -1, dy: -1).contains(composer))
                    XCTAssertTrue(host.frames("workspace-inspector").isEmpty)
                    let editor = try XCTUnwrap(host.views.compactMap { $0 as? PromptEditorTextView }.first)
                    XCTAssertTrue(editor.isEditable)
                    host.checkInside(host.view.convert(editor.visibleRect, from: editor))
                    if width >= 700 && !sidebar {
                        _ = try XCTUnwrap(preview)
                        XCTAssertFalse(composer.intersects(try host.frame("live-file-preview")))
                    } else {
                        XCTAssertNil(preview)
                        try host.inside("run-file-preview")
                    }
                }
            }
        } catch {
            await runtime.engine.finishAgentPass(cancel: true)
            throw error
        }
        await runtime.engine.finishAgentPass(cancel: true)
    }

    /// The schedule dialog is one screen in two columns: what to do on the
    /// left; when, where and the model on the right; nothing scrolls.
    func testScheduleSheetAlignsTheNativeControls() throws {
        let store = try ChatStore(unavailableReason: "Portrait schedule fixture")
        let thread = try store.createThread(mode: .temporary)
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = try XCTUnwrap(TimeZone(secondsFromGMT: 0))
        let coordinator = ScheduledTaskCoordinator(store: store, environment: .init(lane: { _ in nil }, model: { _ in nil }),
            calendar: calendar, managesPower: false)
        for language in ["en", "ru"] {
            let sheet = ScheduleTaskSheet(thread: thread, coordinator: coordinator,
                initialInstructions: "Inspect the changes and summarize the results.")
                .environment(ModelLibrary(rootPaths: [], persistRootPaths: false))
                .environment(RuntimeCoordinator()).environment(\.calendar, calendar)
                .environment(\.timeZone, calendar.timeZone)
                .environment(\.scheduledTaskLanguage, Locale(identifier: language))
            // The card with all six modes keeps one height, that of its
            // tallest mode: 900 pt show every row. In a shorter window the
            // right column scrolls; the left one and the actions stay put.
            let host = Host(sheet, width: ScheduleTaskSheet.width, height: 900, language: language)
            defer { host.close() }
            host.layout()
            try snapshot(host, "schedule-\(Int(ScheduleTaskSheet.width))-\(language)")
            guard verifiesLayout else { continue }
            let date = try host.frame("schedule-date")
            let time = try host.frame("schedule-time")
            let repeatControl = try host.frame("schedule-repeat")
            let repeatRow = try host.frame("schedule-repeat-label")
            let title = try host.frame("schedule-title")
            let instructions = try host.frame("schedule-instructions")
            let save = try host.frame("schedule-save")
            XCTAssertEqual(date.midY, time.midY, accuracy: 1)
            XCTAssertEqual(date.height, time.height, accuracy: 1)
            XCTAssertEqual(date.height, repeatControl.height, accuracy: 1)
            XCTAssertEqual(time.maxX, repeatControl.maxX, accuracy: 1, "The right column's controls end on one line")
            XCTAssertEqual(repeatRow.minX, date.minX, accuracy: 1, "A label starts where the date starts")
            XCTAssertEqual(repeatRow.maxX, repeatControl.maxX, accuracy: 1)
            XCTAssertEqual(title.minX, instructions.minX, accuracy: 1)
            XCTAssertEqual(title.maxX, instructions.maxX, accuracy: 1)
            XCTAssertLessThan(title.maxX, date.minX, "What to do is the left column; when and where the right one")
            XCTAssertFalse(title.intersects(instructions))
            XCTAssertFalse(save.intersects(instructions), "The actions are outside both columns")
            XCTAssertFalse(save.intersects(repeatControl))
            XCTAssertEqual(abs(save.midY - title.midY) > abs(instructions.midY - title.midY), true,
                           "The instructions are between the title and the actions")
            for frame in [date, time, repeatControl, repeatRow, title, instructions, save] { host.checkInside(frame) }
            // Only the instructions editor may scroll; the dialog itself does not.
            for scroll in host.views.compactMap({ $0 as? NSScrollView }) where !(scroll.documentView is NSTextView) {
                XCTAssertLessThanOrEqual(scroll.documentView?.bounds.height ?? 0, scroll.bounds.height + 1)
            }
        }
    }

    func testWidthPolicyReservesChatBeforePreviewAndInspector() {
        let widths: [CGFloat] = [480, 560, 700, 760, 1200]
        for (sidebar, expectedPreview, expectedInspector, expectedInspectorAlone) in [
            (false, [false, false, true, true, true], [false, false, false, false, true], [false, false, true, true, true]),
            (true, [false, false, false, false, true], [false, false, false, false, true], [false, false, false, false, true]),
        ] {
            for (index, width) in widths.enumerated() {
                for inspector in [false, true] {
                    let layout = ConversationPaneWidthPolicy.layout(totalWidth: width, sidebar: sidebar, inspector: inspector, preview: true)
                    XCTAssertEqual(layout.showsPreview, expectedPreview[index], "Width \(width), sidebar \(sidebar)")
                    XCTAssertEqual(layout.showsInspector, inspector && expectedInspector[index])
                    XCTAssertGreaterThanOrEqual(layout.chatPaneWidth, ConversationPaneWidthPolicy.chatPaneMinimumWidth)
                    let withoutPreview = ConversationPaneWidthPolicy.layout(totalWidth: width, sidebar: sidebar,
                        inspector: inspector, preview: false)
                    XCTAssertEqual(withoutPreview.showsInspector, inspector && expectedInspectorAlone[index])
                }
            }
        }
    }

    func testTwoChatsKeepBothComposersWholeAtWindowMinimum() async throws {
        let store = try ChatStore(unavailableReason: "Portrait split fixture")
        let left = try store.createThread(mode: .temporary)
        let right = try store.createThread(mode: .temporary)
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false)
        library.composerDraft(for: left.id).text = String(repeating: "A draft line.\n", count: 15)
        _ = try store.enqueue(prompt: "Queued draft with a wrapped request.", images: [], videos: [], documents: [],
            scheduledFor: Date().addingTimeInterval(3_600), in: right)
        let runtime = RuntimeCoordinator()
        let root = TestFixtureDirectory.root
        let skills = AppSkillLibrary(rootURL: root.appendingPathComponent("portrait-split-skills"))
        let personas = AppPersonaLibrary(storageRootURL: root.appendingPathComponent("portrait-split-personas"),
            mutationAllowed: { false })
        for language in ["en", "ru"] {
            for (width, sidebar): (CGFloat, Bool) in [(560, true), (560, false), (700, false), (1200, true)] {
                let registry = NativeFixtureLayoutRegistry()
                defer { registry.close() }
                let view = ContentView(chatController: ChatController(), applicationDelegate: ApplicationDelegate(),
                    fixtureSelectedThreads: [left, right], fixtureSidebarVisible: sidebar, fixtureInspectorVisible: true,
                    fixtureLayoutRegistry: registry)
                    .environment(runtime).environment(library).environment(store).environment(skills).environment(personas)
                let host = Host(view, width: width, height: 600, language: language)
                defer { host.close() }
                try registry.bind(content: host.view, window: host.window)
                try await host.settle()
                let panes = try registry.snapshot(content: host.view, window: host.window).measurements
                    .filter { $0.tag.role == .pane }.map(\.frame)
                let composers = host.frames("composer")
                XCTAssertEqual(panes.count, 2)
                XCTAssertEqual(composers.count, 2)
                for frame in composers {
                    host.checkInside(frame)
                    XCTAssertEqual(panes.filter { $0.insetBy(dx: -1, dy: -1).contains(frame) }.count, 1)
                }
                XCTAssertFalse(try XCTUnwrap(composers.first).intersects(XCTUnwrap(composers.last)))
            }
        }
    }

    /// What the conversation is doing in an N30 fixture.
    private enum N30Scene: String, CaseIterable {
        case empty
        case writing = "writing-a-file"
        case tool = "waiting-for-a-tool"
        case approval = "waiting-for-approval"
        case paused, finished
        case failed = "stopped-with-an-error"
        /// Review 1: Pause was pressed while a build runs; the run winds down.
        case pausing = "pausing-during-a-build"
        /// Review 1: a resumable pause that needs the user, not an error.
        case contextLimit = "paused-at-the-context-limit"

        var isLive: Bool { self == .writing || self == .tool || self == .approval || self == .pausing }
        /// The picture's number: the first seven in the task's order, the review's after the sheets.
        var number: Int {
            switch self {
            case .pausing: 13
            case .contextLimit: 14
            default: (Self.allCases.firstIndex(of: self) ?? 0) + 1
            }
        }
    }

    /// An Agent conversation with a plan of twelve steps, in one of the states
    /// the run line shows.
    private struct N30WindowFixture {
        let store: ChatStore
        let thread: ChatThread
        let controller: ChatController
        let runtime: RuntimeCoordinator
        let library: ModelLibrary
        let skills: AppSkillLibrary
        let personas: AppPersonaLibrary

        @MainActor
        func content(sidebar: Bool, inspector: Bool) -> some View {
            ContentView(chatController: controller, applicationDelegate: ApplicationDelegate(),
                fixtureSelectedThreads: [thread], fixtureSidebarVisible: sidebar, fixtureInspectorVisible: inspector)
                .environment(runtime).environment(library).environment(store)
                .environment(skills).environment(personas)
                .frame(minWidth: AppWindowLayoutPolicy.minimumWidth, minHeight: AppWindowLayoutPolicy.minimumHeight)
        }
    }

    private static let n30PlanTitles = [
        "Inspect the environment", "Load the Swift skill", "Create the project structure", "Create Package.swift",
        "Implement calculator logic", "Implement the SwiftUI calculator view", "Implement the app entry point",
        "Build and fix errors", "Write automated tests", "Run tests and fix errors",
        "Launch and verify the application", "Create README.md",
    ]

    private func n30Plan(done: Int, current: Bool) -> [AgentRuntime.TaskItem] {
        Self.n30PlanTitles.enumerated().map { index, title in
            .init(title: title, status: index < done ? .done : current && index == done ? .running : .pending)
        }
    }

    /// `stress` fills the transcript with what a narrow column must cope with:
    /// a table, a code block and a path that cannot wrap. Otherwise it is the
    /// short exchange of the approved mockup.
    private func makeN30WindowFixture(_ name: String, scene: N30Scene = .tool, stress: Bool = true,
                                      library: ModelLibrary? = nil,
                                      runtime: RuntimeCoordinator? = nil) throws -> N30WindowFixture {
        let store = try ChatStore(unavailableReason: "N30 \(name) fixture")
        let thread = try store.createThread(mode: .temporary)
        thread.title = "Native macOS calculator"
        thread.agentMode = true
        thread.projectContextEnabled = true
        thread.livePlanExpandedStorage = true
        thread.thinkingEnabled = true
        thread.reasoningStrength = .medium
        let root = TestFixtureDirectory.root
        let project = root.appendingPathComponent("n30-" + name).appendingPathComponent(stress ? projectName : "Swift calculator")
        try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
        thread.projectPath = project.path
        let status = ProjectFolderSelection.status(project.path, publishesPresentation: false)
        XCTAssertNotNil(status.path)
        ProjectFolderPresentation.shared.replaceFromAdmission(project.path, status: status)
        ProjectAccessPolicy.apply(.allowCommands, to: thread)
        let start = Date(timeIntervalSinceNow: -900)
        let prompt = "You are an autonomous Swift software engineer. Build a complete native macOS Calculator "
            + "application with a graphical interface using SwiftUI" + (stress ? ", with tests and a README." : ".")
        var messages: [StoredMessage] = []
        if scene != .empty {
            let request = StoredMessage(role: "user", content: prompt, timestamp: start)
            request.turnModeStorage = ComposerWorkMode.agent.rawValue
            messages.append(request)
            if stress {
                let unbroken = String(repeating: "ModelTestApplicationSupportDirectory/", count: 6)
                messages.append(StoredMessage(role: "assistant", content: """
                    Dark mode looks good (light mode would also work), and VoiceOver labels use Unicode operators that stay readable.

                    **Project Path**

                    `/Users/example/Desktop/\(unbroken)Calculator`

                    | Feature | Status | Notes that make this table wider than a narrow conversation column |
                    | --- | --- | --- |
                    | Basic arithmetic with keyboard input | Done | Addition, subtraction, multiplication and division |
                    | Special keys and percent | Done | AC, sign change and percent |

                    ```swift
                    let aVeryLongLineOfCodeThatCannotWrap = CalculatorEngine(displayFormatter: .decimal, memory: .empty, history: [])
                    ```

                    Теперь создаю README.md и инициализирую Git — длинный русский абзац проверяет перенос строк в узком окне.
                    """, timestamp: start.addingTimeInterval(1)))
            } else {
                messages.append(StoredMessage(role: "assistant", content: "Environment inspected: Swift 6.4.2, Xcode 27.2, "
                    + "the directory is clean. The skill loaded. Now I'll create the project structure.",
                    timestamp: start.addingTimeInterval(1)))
                let created = StoredMessage(role: "tool", content: "Created Package.swift", timestamp: start.addingTimeInterval(2))
                created.toolName = "write_file"; created.toolSummary = "Package.swift"; created.toolRelativePath = "Package.swift"
                created.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
                created.toolDiffText = "--- /dev/null\n+++ b/Package.swift\n@@ -0,0 +1,3 @@\n"
                    + "+// swift-tools-version: 6.0\n+import PackageDescription\n+let package = Package(name: \"Calculator\")\n"
                messages.append(created)
                messages.append(StoredMessage(role: "assistant", content: scene == .finished
                    ? "The calculator is built and tested, and the README describes how to run it."
                    : "Now creating the CalculatorCore logic and the SwiftUI interface.",
                    timestamp: start.addingTimeInterval(3)))
            }
        }
        for message in messages {
            thread.modelContext?.insert(message)
            thread.messages.append(message)
        }
        let controller = ChatController()
        switch scene {
        case .empty:
            break
        case .writing, .tool, .approval, .pausing:
            controller.activeThreadReference = try store.persistence.reference(to: thread, operation: "N30 \(name) geometry")
            controller.isGenerating = true
            let state: RunActivityState = scene == .writing ? .preparingToolCall
                : scene == .approval ? .waitingForApproval
                : scene == .pausing ? .pausing
                : .runningTool("run_project_command", target: nil, action: .build)
            controller.runActivity = .init(state: state, startedAt: start, lastToolActivityAt: Date(timeIntervalSinceNow: -42),
                step: 81, maximumSteps: 200, tasks: n30Plan(done: scene == .tool || scene == .pausing ? 7 : 4, current: true),
                planningEnabled: true, planStepsSinceUpdate: 0)
        case .paused, .finished, .failed, .contextLimit:
            let record = AgentRunRecord(kind: "agent", goal: prompt,
                status: scene == .paused ? .pausedByUser : scene == .finished ? .completed
                    : scene == .contextLimit ? .pausedForContext : .failed, thread: thread)
            record.createdAt = start
            record.updatedAt = start.addingTimeInterval(840)
            var state = AgentRuntime.AgentState(id: record.id, task: prompt)
            state.planningEnabledStorage = true
            state.tasks = n30Plan(done: scene == .finished ? 12 : scene == .paused ? 5 : scene == .contextLimit ? 9 : 7,
                current: scene != .finished)
            record.runtimeState = state
            if scene == .failed { record.lastError = "The build failed twice: missing return in a closure expected to return 'Double'." }
            thread.modelContext?.insert(record)
            thread.runRecords.append(record)
            if scene == .finished { messages.last?.totalDurationSeconds = 846 }
            for message in messages where !message.isUser { message.toolRunIdentifier = record.id.uuidString.lowercased() }
        }
        let library = library ?? ModelLibrary(rootPaths: [], persistRootPaths: false)
        library.composerDraft(for: thread.id).text = scene.isLive ? "Add a note for the next step." : ""
        return N30WindowFixture(store: store, thread: thread, controller: controller, runtime: runtime ?? RuntimeCoordinator(),
            library: library, skills: AppSkillLibrary(rootURL: root.appendingPathComponent("n30-\(name)-skills")),
            personas: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("n30-\(name)-personas"),
                mutationAllowed: { false }))
    }

    /// N30. At every width the window allows, with the sidebar open and
    /// closed, the conversation is laid out inside its own column: text wraps,
    /// the run line shortens its text, the composer's controls keep one row, and a
    /// table or a code block scrolls inside its own box. The window is wide,
    /// with Files and Git beside the conversation, is narrowed to its minimum,
    /// widened and narrowed again: the second narrowing is how the
    /// conversation used to stay wider than the window.
    func testConversationStaysInsideItsColumnAtEveryWindowWidth() async throws {
        let fixture = try makeN30WindowFixture("narrow")
        let minimum = AppWindowLayoutPolicy.minimumWidth
        for language in ["en", "ru"] {
            for sidebar in [true, false] {
                let host = ResizableHost(fixture.content(sidebar: sidebar, inspector: true),
                    width: 1_200, height: 900, language: language)
                defer { host.close() }
                try await host.settle()
                guard verifiesLayout else { continue }
                // Wide: Files and Git has its own column beside the conversation.
                XCTAssertEqual(host.frames("workspace-inspector").count, 1, "The wide window shows Files and Git")
                try assertConversationInsideItsColumn(host, width: 1_200, sidebar: sidebar, name: "\(language) wide")
                for width: CGFloat in [900, 700, 641, minimum + 25, minimum] {
                    host.resize(width: width, height: 900)
                    try await host.settle()
                    try assertConversationInsideItsColumn(host, width: width, sidebar: sidebar,
                        name: "\(language) \(Int(width)) sidebar \(sidebar)")
                }
                // At the minimum the sidebar keeps its place and the conversation has the rest.
                let column = try host.frame("workspace-chat-column")
                XCTAssertEqual(column.width, sidebar ? ConversationPaneWidthPolicy.chatPaneMinimumWidth : minimum, accuracy: 1)
                XCTAssertTrue(host.frames("workspace-inspector").isEmpty)
                // The run line, the plan's progress and the composer's controls are all there, inside the column.
                // The composer's controls stay in one row: beside the sidebar, in the narrowest
                // column, the context reading has left it (`ComposerRowLayout`).
                XCTAssertEqual(try host.frame("composer-controls").height, ComposerControlMetrics.actionSize, accuracy: 0.5)
                // The plan is the feed: nothing is docked above the composer, and the
                // plan's header and step rows stand in the transcript, no wider than
                // the column (the transcript scrolls, so only their sides are held).
                for id in ["agent-plan-dock", "agent-plan-toggle", "agent-plan-items"] {
                    XCTAssertTrue(host.frames(id).isEmpty, "\(id) must be gone: the plan is the feed")
                }
                // The feed ends with the step in work (8 of 12); the steps ahead
                // are in the plan the composer and the header open, not in the feed.
                for id in ["feed-step-9", "feed-step-12"] {
                    XCTAssertTrue(host.frames(id).isEmpty, "\(id) has not begun and must not be drawn")
                }
                for id in ["feed-plan", "feed-plan-header", "feed-step-1", "feed-step-5", "feed-step-8"] {
                    let frames = host.frames(id)
                    XCTAssertFalse(frames.isEmpty, "\(id) is missing at the minimum width")
                    for frame in frames {
                        XCTAssertGreaterThan(frame.width, 0, id)
                        XCTAssertGreaterThanOrEqual(frame.minX, column.minX - 1, "\(id) \(frame) vs \(column)")
                        XCTAssertLessThanOrEqual(frame.maxX, column.maxX + 1, "\(id) \(frame) vs \(column)")
                    }
                }
                for id in ["progress", "plan-progress", "composer-plan",
                           "composer", "composer-controls", "composer-model-slot",
                           "composer-stop", "project-select"] + (sidebar ? [] : ["composer-context"]) {
                    let frames = host.frames(id)
                    XCTAssertFalse(frames.isEmpty, "\(id) is missing at the minimum width")
                    for frame in frames {
                        XCTAssertGreaterThan(frame.width, 0, id)
                        XCTAssertTrue(column.insetBy(dx: -1, dy: -1).contains(frame), "\(id) \(frame) vs \(column)")
                    }
                }
                // Wide again: the conversation takes the room back, and Files and
                // Git returns beside it. It is now a pane that was added to the row
                // of columns after their first layout.
                host.resize(width: 1_200, height: 900)
                try await host.settle()
                try assertConversationInsideItsColumn(host, width: 1_200, sidebar: sidebar, name: "\(language) wide again")
                XCTAssertEqual(host.frames("workspace-inspector").count, 1, "Files and Git is back in the wide window")
                // Narrow once more. This is what main could not do: its split view
                // went on asking for the width of a pane that had been added to it
                // and removed again (340 + 1 + 300 pt), so the conversation was laid
                // out wider than the window.
                for width: CGFloat in [minimum + 25, minimum] {
                    host.resize(width: width, height: 900)
                    try await host.settle()
                    try assertConversationInsideItsColumn(host, width: width, sidebar: sidebar,
                        name: "\(language) \(Int(width)) again, sidebar \(sidebar)")
                }
                XCTAssertTrue(host.frames("workspace-inspector").isEmpty)
            }
        }
    }

    /// N30. Every control of the old status box and of the composer is in the
    /// real window, under its accessibility identifier, at the default width
    /// and at the minimum width with the sidebar open.
    func testEveryStatusAndComposerControlIsStillInTheWindow() async throws {
        let fixture = try makeN30WindowFixture("controls")
        try await N30Accessibility.withTree {
            for width in [1_200, AppWindowLayoutPolicy.minimumWidth] {
                let host = ResizableHost(fixture.content(sidebar: true, inspector: false),
                    width: width, height: 900, language: "en")
                defer { host.close() }
                host.window.orderFront(nil)
                try await host.settle()
                guard verifiesLayout else { continue }
                let elements = N30Accessibility.elements(in: host.view)
                let found = Set(elements.map(\.identifier))
                for identifier in [
                    // The run line: mark, clock (its tooltip keeps step, tokens, speed, plan and verdicts), Pause.
                    "agent-pinned-run", "run.mark.waitingForTool", "agent-progress-line", "agent-run-pause",
                    // The plan's progress line, and the plan itself in the feed.
                    "composer.planProgress", "feed-plan", "feed-plan-header",
                    // The step in the run line and the plan's count: both open the whole plan.
                    "composer.plan", "feed-plan-open",
                    // The composer's controls.
                    "composer.add", "composer.mode", "access.permissions", "project.select",
                    "composer.contextCount", "composer.model", "composer.followUp", "composer.stop",
                    // The toolbar's menu with Runtime details and the Context inspector.
                    "workspace.details",
                ] {
                    XCTAssertTrue(found.contains(identifier), "\(identifier) is missing at \(Int(width)) pt; found \(found.sorted())")
                }
                XCTAssertEqual(elements.first { $0.identifier == "run.mark.waitingForTool" }?.label,
                    String(localized: "Waiting for a tool"))
                XCTAssertEqual(elements.first { $0.identifier == "composer.planProgress" }?.label,
                    String(localized: "\(7) of \(12) plan steps done"))
                XCTAssertFalse(found.contains("agent-run-stop"), "Stop is the composer's one round button")
                host.window.orderOut(nil)
            }
        }
    }

    /// N30 renders every requested screen and all nine eye states. LLMINI_N30_RENDERS
    /// names the folder that receives them; the language is the one the tests
    /// run in. Nothing here asserts a look; the layout tests do that.
    func testN30RendersComposerAndStatusStates() async throws {
        guard let output = ProcessInfo.processInfo.environment["LLMINI_N30_RENDERS"], !output.isEmpty else {
            throw XCTSkip("Set LLMINI_N30_RENDERS to produce the reference renders")
        }
        let directory = URL(fileURLWithPath: output, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let language = AppLanguagePolicy.activeIdentifier
        let root = TestFixtureDirectory.root
        let model = DiscoveredModel(name: "Qwen3.6-35B-A3B-4bit", inspection: .init(
            canonicalURL: root.appendingPathComponent("n30-render-model"), format: .mlxSafetensors,
            architecture: "qwen3_5_text", kind: .llm,
            capabilities: .init(contextWindow: 65_536, toolCalling: .declared, thinkingControl: .declared,
                reasoningEffortControl: .declared, reasoningStrengths: [.low, .medium, .high]),
            weightLayout: .single("model.safetensors"), sizeBytes: 80_000_000, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        let defaults = UserDefaults.standard
        let prior = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
        defer { defaults.setVolatileDomain(prior, forName: UserDefaults.argumentDomain) }

        func write(_ host: ResizableHost, _ name: String, dark: Bool, around ids: [String] = []) throws {
            // A close-up takes the given surfaces with a margin; otherwise the whole window.
            var rect = host.view.bounds
            if !ids.isEmpty {
                let frames = ids.flatMap { host.frames($0) }
                guard let first = frames.first else { return XCTFail("\(name): no \(ids) to picture") }
                rect = frames.dropFirst().reduce(first) { $0.union($1) }.insetBy(dx: -20, dy: -16)
                    .intersection(host.view.bounds).integral
            }
            // Render at two pixels per point regardless of the display scale.
            let bitmap = try XCTUnwrap(NSBitmapImageRep(bitmapDataPlanes: nil,
                pixelsWide: Int(rect.width * 2), pixelsHigh: Int(rect.height * 2), bitsPerSample: 8,
                samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                bytesPerRow: 0, bitsPerPixel: 0))
            bitmap.size = rect.size
            host.view.cacheDisplay(in: rect, to: bitmap)
            let data = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
            try data.write(to: directory.appendingPathComponent("\(name)-\(language)-\(dark ? "dark" : "light").png"))
        }

        for scene in N30Scene.allCases {
            let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(model: model))
            await library.scan()
            library.selectedModelID = model.id
            let runtime = RuntimeCoordinator()
            // A run that is going on, and a run that has just finished, still has its model in memory.
            if scene != .empty {
                runtime.engine._installLoadedMetadataForTesting(model, tokensPerSecond: 9, simulatesLoadedContainer: true)
            }
            let fixture = try makeN30WindowFixture("render-" + scene.rawValue, scene: scene, stress: false,
                library: library, runtime: runtime)
            // Waiting for a tool shows the plan folded to one line, and a context
            // close enough to compaction that its count turns to the text colour.
            fixture.thread.contextTokens = scene == .empty ? 0 : scene == .tool ? 58_900 : 10_100
            if scene == .tool { fixture.thread.livePlanExpandedStorage = false }
            if scene.isLive {
                // The sidebar marks a chat as working while its controller holds a run.
                fixture.controller.activeHandle = try runtime.runSupervisor.start(operation: { _ in })
            }
            defer { fixture.controller.activeHandle = nil }
            if scene == .writing {
                // The model is streaming a file: the same receipts the app reads.
                runtime.engine.beginContextInspection(runID: UUID(), threadID: fixture.thread.id)
                runtime.engine._installMLXFullHistoryTestingRuntime { _, _, _ in AsyncThrowingStream { $0.finish() } }
                _ = try await runtime.engine.fullHistoryAgentPassStream(system: "", messages: [.user("Render")],
                    tools: [], parameters: .init(), thinkingEnabled: false)
                let progress = try XCTUnwrap(runtime.engine.agentActivityReader(for: fixture.thread.id)).tokens
                progress.recordToken(decoded: #"<tool_call>{"name":"write_file","arguments":{"path":"Sources/CalculatorEngine.swift","content":""#
                    + String(repeating: #"    case add, subtract, multiply, divide\n"#, count: 14))
                progress.flushTargetParserForTesting()
            }
            // The mockup shows the conversation alone; the live file preview has its own picture below.
            defaults.setVolatileDomain(prior.merging([StreamedFilePreviewPresentation.visibilityKey: false]) { _, new in new },
                forName: UserDefaults.argumentDomain)
            for dark in [true, false] {
                let host = ResizableHost(fixture.content(sidebar: true, inspector: false), width: 1_280, height: 860,
                    language: language, dark: dark)
                try await host.settle()
                try await host.settle()
                try write(host, String(format: "%02d-", scene.number) + scene.rawValue, dark: dark)
                // Close-ups of the plan list and the composer.
                switch scene {
                case .writing:
                    try write(host, "11-plan-list-open", dark: dark, around: ["agent-plan-dock"])
                    try write(host, "12-composer-model-writing", dark: dark, around: ["composer"])
                    // Review 1: the 1 pt hairline and, under it, all 2 pt of the progress line.
                    try write(host, "16-progress-line-close-up", dark: dark, around: ["plan-progress"])
                case .tool:
                    try write(host, "11-plan-list-folded", dark: dark, around: ["agent-plan-dock"])
                    try write(host, "12-composer-context-near-compaction", dark: dark, around: ["composer"])
                case .empty:
                    try write(host, "12-composer-idle", dark: dark, around: ["composer"])
                default:
                    break
                }
                if scene == .writing {
                    // Reproduce the clipping by narrowing the window to 570 pt,
                    // widening it, then narrowing again with Files and Git open.
                    let reflow = ResizableHost(fixture.content(sidebar: true, inspector: true), width: 1_200, height: 860,
                        language: language, dark: dark)
                    try await reflow.settle()
                    for width: CGFloat in [570, 1_200, 570] {
                        reflow.resize(width: width, height: 860)
                        try await reflow.settle()
                    }
                    try await reflow.settle()
                    try write(reflow, "08-narrow-570-sidebar-open", dark: dark)
                    reflow.close()
                    // The narrow window: the minimum width with the sidebar open and with it closed.
                    for (suffix, sidebar) in [("sidebar-open", true), ("sidebar-closed", false)] {
                        let narrow = ResizableHost(fixture.content(sidebar: sidebar, inspector: false),
                            width: AppWindowLayoutPolicy.minimumWidth, height: 860, language: language, dark: dark)
                        try await narrow.settle()
                        try await narrow.settle()
                        try write(narrow, "08-narrow-560-" + suffix, dark: dark)
                        narrow.close()
                    }
                }
                host.close()
            }
            if scene == .writing {
                // The same moment with the live file preview, as the window shows it by default.
                defaults.setVolatileDomain(prior.merging([StreamedFilePreviewPresentation.visibilityKey: true]) { _, new in new },
                    forName: UserDefaults.argumentDomain)
                for dark in [true, false] {
                    let host = ResizableHost(fixture.content(sidebar: true, inspector: false), width: 1_280, height: 860,
                        language: language, dark: dark)
                    try await host.settle()
                    try await host.settle()
                    try write(host, "02-writing-a-file-with-live-preview", dark: dark)
                    host.close()
                }
                await runtime.engine.finishAgentPass(cancel: true)
            }
        }

        // The eye in each of its nine states: large, with its name and what it
        // does, and in the run line it belongs to.
        let stream = GenerationTokenProgress()
        stream.recordToken(decoded: "<tool_call><function=write_file><parameter=path>CalculatorEngine.swift</parameter>"
            + "<parameter=content>import Foundation\n")
        stream.flushTargetParserForTesting()
        defer { stream.finish() }
        let paused = String(localized: "Task paused")
        func line(_ behaviour: EyeBehaviour) -> AnyView {
            func live(_ state: RunActivityState) -> AnyView {
                // Only the writing line reads the stream: it names the file being written.
                var source: (@MainActor () -> GenerationTokenProgress.Snapshot?)?
                if behaviour == .writing { source = { stream.snapshot } }
                let activity = RunActivityPresentation(state: state, startedAt: Date(timeIntervalSinceNow: -61))
                return AnyView(AgentPinnedRunBar(activity: activity, streamActivity: source,
                    onPause: {}, onStop: {}))
            }
            func resting(_ mark: RunMark, _ title: String, _ detail: String, loaded: Bool = true, action: String? = nil) -> AnyView {
                AnyView(ComposerRunStateLine(mark: mark, title: title, detail: detail, isModelLoaded: loaded) {
                    if let action {
                        Button(action) {}.buttonStyle(ComposerRunActionStyle()).composerTrailing()
                    }
                })
            }
            // "5 of 12" in the app's own words, as the run line of a saved run says it.
            func position(_ done: Int) -> String {
                AgentPlanChecklistProgress(tasks: n30Plan(done: done, current: done < 12)).positionText()
            }
            switch behaviour {
            case .asleep: return resting(.paused, paused, position(5), loaded: false, action: String(localized: "Resume"))
            case .waiting: return resting(.paused, paused, position(5), action: String(localized: "Resume"))
            case .reading: return live(.readingContext(tokens: 9_000, etaSeconds: nil, phase: .processing, newTokens: 211))
            case .thinking: return live(.reasoning)
            case .writing: return live(.preparingToolCall)
            case .waitingForTool: return live(.runningTool("run_project_command", target: nil, action: .build))
            case .waitingForYou: return live(.waitingForApproval)
            case .done: return resting(.done, RunMark.done.accessibilityLabel, position(12))
            case .error: return resting(.failed, RunMark.failed.accessibilityLabel, position(7), action: String(localized: "Retry"))
            }
        }
        // Captions from the design sketch for this reference render.
        let russian = language.hasPrefix("ru")
        func caption(_ behaviour: EyeBehaviour) -> (name: String, note: String) {
            // English name and note, then the Russian ones.
            let text: (String, String, String, String)
            switch behaviour {
            case .asleep:
                text = ("Asleep", "the model is not loaded: the eye is closed", "Спит", "модель не загружена: глаз закрыт")
            case .waiting:
                text = ("Waiting", "grey pupil, blinks now and then", "Ждёт", "серый зрачок, изредка моргает")
            case .reading:
                text = ("Reading", "scans the lines, left to right", "Читает", "бегает по строкам")
            case .thinking:
                text = ("Thinking", "looks up and lights: the former lightbulb",
                        "Думает", "смотрит вверх и «зажигается» — это бывшая лампочка")
            case .writing:
                text = ("Writing", "one steady sweep along the line", "Пишет", "ведёт строку")
            case .waitingForTool:
                text = ("Waiting for a tool", "ring pupil looks aside, a dot goes round",
                        "Ждёт инструмент", "зрачок-кольцо смотрит в сторону, вокруг ходит точка")
            case .waitingForYou:
                text = ("Waiting for you", "ring pupil looks straight and breathes",
                        "Ждёт вас", "зрачок-кольцо смотрит прямо и «дышит»")
            case .done:
                text = ("Done", "a content squint, no colour", "Готово", "довольный прищур, без цвета")
            case .error:
                text = ("Error", "one short shake, a small red pupil",
                        "Ошибка", "вздрагивает один раз, зрачок сужен и красный")
            }
            return russian ? (text.2, text.3) : (text.0, text.1)
        }
        let columns = Array(repeating: GridItem(.flexible(), spacing: 12, alignment: .topLeading), count: 3)
        for dark in [true, false] {
            let sheet = VStack(alignment: .leading, spacing: 22) {
                LazyVGrid(columns: columns, alignment: .leading, spacing: 12) {
                    ForEach(EyeBehaviour.allCases, id: \.self) { behaviour in
                        HStack(alignment: .center, spacing: 14) {
                            EyeMarkGlyph(behaviour: behaviour, side: 50, animation: .off)
                                .frame(width: 50, height: 50)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(verbatim: caption(behaviour).name)
                                    .font(LLMiniType.body.weight(.medium)).foregroundStyle(LLMiniUI.textPrimary)
                                Text(verbatim: caption(behaviour).note)
                                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                            Spacer(minLength: 0)
                        }
                        .padding(.horizontal, 14).padding(.vertical, 12)
                        .frame(maxWidth: .infinity, minHeight: 84, alignment: .leading)
                        .background(LLMiniUI.surfaceRaised, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                    }
                }
                VStack(alignment: .leading, spacing: 10) {
                    ForEach(EyeBehaviour.allCases, id: \.self) { behaviour in
                        HStack(spacing: 16) {
                            Text(verbatim: caption(behaviour).name)
                                .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                                .frame(width: 130, alignment: .leading)
                            line(behaviour)
                                .padding(.horizontal, 16).padding(.vertical, 8)
                                .background(LLMiniUI.surfaceRaised, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                                .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(LLMiniUI.line))
                        }
                    }
                }
            }
            .padding(28)
            .frame(width: 860, height: 830, alignment: .topLeading)
            let host = ResizableHost(sheet, width: 860, height: 830, language: language, dark: dark)
            try await host.settle()
            try await host.settle()
            try write(host, "09-eye-nine-states", dark: dark)
            host.close()
        }

        // The setting: Settings ▸ General ▸ Appearance ▸ Eye animation.
        let suite = "n30.render." + UUID().uuidString
        let settings = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { settings.removePersistentDomain(forName: suite) }
        for dark in [true, false] {
            let pane = AppThemeSettingsView(defaults: settings).padding(24)
                .frame(width: 560, height: 190, alignment: .topLeading)
            let host = ResizableHost(pane, width: 560, height: 190, language: language, dark: dark)
            try await host.settle()
            try write(host, "10-settings-eye-animation", dark: dark)
            host.close()
        }

        // Review 1: the run lines whose mark changed, each as the top of a composer with its
        // progress line under the hairline. Winding down is grey; a pause that needs the user
        // is a ring; only a run that really failed is red.
        let plan = n30Plan(done: 9, current: true)
        func reviewLine(_ state: RunActivityState) -> (AnyView, RunMark) {
            let activity = RunActivityPresentation(state: state, startedAt: Date(timeIntervalSinceNow: -61))
            return (AnyView(AgentPinnedRunBar(activity: activity, onPause: {}, onStop: {})), RunMarkPolicy.mark(for: state))
        }
        func reviewRest(_ status: AgentRunStatus, critical: Bool, _ title: String, action: String) -> (AnyView, RunMark) {
            let mark = RunMarkPolicy.mark(forSaved: status, isCritical: critical) ?? .paused
            return (AnyView(ComposerRunStateLine(mark: mark, title: title,
                detail: AgentPlanChecklistProgress(tasks: plan).positionText()) {
                Button(action) {}.buttonStyle(ComposerRunActionStyle()).composerTrailing()
            }), mark)
        }
        let reviewRows: [(String, String, (AnyView, RunMark))] = [
            ("Pause during a build", "Пауза во время сборки", reviewLine(.pausing)),
            ("Stop", "Стоп", reviewLine(.stopping)),
            ("Hand-off", "Передача другой модели", reviewLine(.waitingForHandoff)),
            ("Preparing files", "Подготовка файлов", reviewLine(.preparingFiles(.attachments))),
            ("Context limit", "Предел контекста", reviewRest(.pausedForContext, critical: true,
                String(localized: "Task paused — context limit reached"), action: String(localized: "Compact & Continue"))),
            ("Not enough memory", "Не хватает памяти", reviewRest(.pausedResumable, critical: true,
                String(localized: "Agent paused — not enough memory"), action: String(localized: "Resume"))),
            ("Failed", "Ошибка", reviewRest(.failed, critical: false, RunMark.failed.accessibilityLabel,
                action: String(localized: "Retry"))),
        ]
        for dark in [true, false] {
            let sheet = VStack(alignment: .leading, spacing: 12) {
                ForEach(Array(reviewRows.enumerated()), id: \.offset) { _, row in
                    HStack(spacing: 16) {
                        Text(verbatim: russian ? row.1 : row.0)
                            .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                            .frame(width: 150, alignment: .leading)
                        VStack(spacing: 0) {
                            if let progress = PlanProgressLinePolicy.model(tasks: plan, mark: row.2.1) {
                                PlanProgressLine(model: progress).padding(.top, 1)
                            }
                            row.2.0.padding(.horizontal, 16).padding(.vertical, 8)
                        }
                        .background(LLMiniUI.surfaceRaised)
                        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                        .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(LLMiniUI.line))
                    }
                }
            }
            .padding(28)
            .frame(width: 860, height: 470, alignment: .topLeading)
            let host = ResizableHost(sheet, width: 860, height: 470, language: language, dark: dark)
            try await host.settle()
            try await host.settle()
            try write(host, "15-review-1-run-lines", dark: dark)
            host.close()
        }

        // Review 1: an instruction in place of the composer's placeholder takes two lines
        // in a narrow column instead of losing its end.
        for dark in [true, false] {
            let draft = ComposerDraft()
            var field = PromptField(isGenerating: false, isModelLoaded: true, isInputEnabled: false,
                disabledPlaceholder: String(localized: "Project unavailable. Choose the folder again."),
                supportsImages: true, supportsVideo: true, attachmentsEnabled: true,
                maximumPromptBytes: ChatContentPolicy.maxUserPromptBytes, queuedTurns: [],
                onSend: { _, _, _, _ in true }, onQueue: { _, _, _, _, _, _ in true },
                onRemoveQueuedTurn: { _ in }, onStop: {}, draft: draft)
            field.contextMeter = .init(usedTokens: 0, contextLimit: 64_000)
            field.leadingItems = [.init("mode", ComposerTextControlLabel(title: String(localized: "Agent")))]
            let pane = field.environment(RuntimeCoordinator())
                .environment(ModelLibrary(rootPaths: [], persistRootPaths: false))
                .padding(16).frame(width: 340, alignment: .topLeading)
            let host = ResizableHost(pane, width: 340, height: 170, language: language, dark: dark)
            try await host.settle()
            try await host.settle()
            try write(host, "17-composer-long-instruction", dark: dark)
            host.close()
        }
    }

    /// Nothing that begins inside the conversation's column ends outside it,
    /// and nothing at all is laid out past the window's edges. Content inside
    /// a box that scrolls sideways is the one exception: the box is checked.
    @MainActor
    private func assertConversationInsideItsColumn(_ host: ResizableHost, width: CGFloat, sidebar: Bool, name: String,
                                                   file: StaticString = #filePath, line: UInt = #line) throws {
        let bounds = host.view.bounds
        XCTAssertEqual(bounds.width, width, accuracy: 1, name, file: file, line: line)
        // The composer must stay inside the window.
        for composer in host.frames("composer") {
            XCTAssertGreaterThan(composer.width, 0, name, file: file, line: line)
            XCTAssertTrue(bounds.insetBy(dx: -1, dy: -1).contains(composer),
                "\(name): the composer \(composer) leaves the window \(bounds)", file: file, line: line)
        }
        let columns = try XCTUnwrap(host.frames("workspace-columns").first, name, file: file, line: line)
        let column = try XCTUnwrap(host.frames("workspace-chat-column").first, name, file: file, line: line)
        let sidebarWidth = ConversationPaneWidthPolicy.layout(totalWidth: width, sidebar: sidebar,
            inspector: false, preview: false).sidebarWidth
        XCTAssertEqual(columns.minX, sidebarWidth, accuracy: 1, name, file: file, line: line)
        XCTAssertEqual(columns.maxX, width, accuracy: 1, "\(name): the columns end at the window's edge", file: file, line: line)
        XCTAssertEqual(column.minX, columns.minX, accuracy: 1, name, file: file, line: line)
        XCTAssertLessThanOrEqual(column.maxX, columns.maxX + 1, name, file: file, line: line)
        XCTAssertGreaterThanOrEqual(column.width, min(ConversationPaneWidthPolicy.chatPaneMinimumWidth, columns.width) - 1,
            name, file: file, line: line)
        if host.frames("workspace-inspector").isEmpty, host.frames("workspace-preview-column").isEmpty {
            XCTAssertEqual(column.maxX, width, accuracy: 1, "\(name): the conversation alone fills what is left", file: file, line: line)
        }
        for (identifier, frame) in host.surfaces {
            XCTAssertGreaterThanOrEqual(frame.minX, -1, "\(name): \(identifier) \(frame)", file: file, line: line)
            XCTAssertLessThanOrEqual(frame.maxX, width + 1, "\(name): \(identifier) \(frame)", file: file, line: line)
            // The row of columns is the one surface that spans them.
            if identifier != "conversation.geometry.workspace-columns", host.begins(frame, inside: column) {
                XCTAssertLessThanOrEqual(frame.maxX, column.maxX + 1,
                    "\(name): \(identifier) \(frame) extends past the conversation column \(column)", file: file, line: line)
            }
        }
        var checkedViews = 0
        for (kind, frame, isContent) in host.visibleViewFrames {
            XCTAssertGreaterThanOrEqual(frame.minX, -1, "\(name): \(kind) \(frame)", file: file, line: line)
            XCTAssertLessThanOrEqual(frame.maxX, width + 1, "\(name): \(kind) \(frame)", file: file, line: line)
            // A container may hold several columns; a text view, a label, a
            // mark or a scrolling box belongs to one.
            if isContent, host.begins(frame, inside: column) {
                checkedViews += 1
                XCTAssertLessThanOrEqual(frame.maxX, column.maxX + 1,
                    "\(name): \(kind) \(frame) extends past the conversation column \(column)", file: file, line: line)
            }
        }
        XCTAssertGreaterThan(checkedViews, 3, "\(name): the conversation's own views were measured", file: file, line: line)
    }

    private func snapshot(_ host: Host, _ name: String) throws {
        guard let snapshotPhase else { return }
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/n20")
        let bitmap = try XCTUnwrap(host.view.bitmapImageRepForCachingDisplay(in: host.view.bounds))
        host.view.cacheDisplay(in: host.view.bounds, to: bitmap)
        let data = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
        try data.write(to: root.appendingPathComponent("\(snapshotPhase)-\(name).png"))
    }

    /// A window whose width changes while one root view stays mounted, as the
    /// user's window does. `Host` fixes its size for the life of the view.
    @MainActor
    private final class ResizableHost {
        let window: NSWindow
        let view: NSHostingView<AnyView>
        init<V: View>(_ root: V, width: CGFloat, height: CGFloat, language: String, dark: Bool = true) {
            view = NSHostingView(rootView: AnyView(root.environment(\.inspectsConversationGeometry, true)
                .environment(\.locale, Locale(identifier: language))
                .environment(\.colorScheme, dark ? .dark : .light)
                .background(LLMiniUI.surfaceBase)))
            // The window says it is visible, so marks and live labels behave as on screen.
            window = N30OffscreenWindow.make(width: width, height: height, dark: dark)
            window.contentView = view
            resize(width: width, height: height)
        }
        func resize(width: CGFloat, height: CGFloat) {
            window.setContentSize(CGSize(width: width, height: height))
            view.frame = CGRect(x: 0, y: 0, width: width, height: height)
        }
        func layout() { view.layoutSubtreeIfNeeded(); window.displayIfNeeded() }
        func settle() async throws {
            layout()
            try await Task.sleep(for: .milliseconds(350))
            layout()
        }
        func close() { window.contentView = nil; window.close() }
        private func descendants(_ root: NSView) -> [NSView] { root.subviews.flatMap { [$0] + descendants($0) } }
        func frame(_ id: String) throws -> CGRect { try XCTUnwrap(frames(id).first, id) }
        func frames(_ id: String) -> [CGRect] {
            descendants(view).filter { $0.identifier?.rawValue == "conversation.geometry." + id }
                .map { view.convert($0.bounds, from: $0) }
        }
        /// Every geometry surface that has a size, with its name.
        var surfaces: [(String, CGRect)] {
            descendants(view).compactMap { child in
                guard let identifier = child.identifier?.rawValue, identifier.hasPrefix("conversation.geometry."),
                      child.bounds.width > 0, child.bounds.height > 0, !inSidewaysScroll(child) else { return nil }
                return (identifier, view.convert(child.bounds, from: child))
            }
        }
        /// Every visible AppKit view that has a size and is not the content
        /// of a box that scrolls sideways. `isContent` marks a view that
        /// belongs to one column: a view without subviews, or a scroll view.
        /// A geometry surface's own marker is not content: `surfaces` has it,
        /// and the marker of the row of columns spans them by design.
        var visibleViewFrames: [(String, CGRect, Bool)] {
            descendants(view).compactMap { child in
                guard child.bounds.width > 0, child.bounds.height > 0, !child.isHiddenOrHasHiddenAncestor,
                      !inSidewaysScroll(child) else { return nil }
                let isMarker = child.identifier?.rawValue.hasPrefix("conversation.geometry.") == true
                return (String(describing: type(of: child)), view.convert(child.bounds, from: child),
                        !isMarker && (child.subviews.isEmpty || child is NSScrollView))
            }
        }
        /// The view is inside the document of a scroll view whose document is
        /// wider than what the scroll view shows.
        private func inSidewaysScroll(_ child: NSView) -> Bool {
            var ancestor = child.superview
            while let current = ancestor, current !== view {
                if let clip = current as? NSClipView, let scroll = clip.superview as? NSScrollView,
                   let document = scroll.documentView, document.frame.width > clip.bounds.width + 1 {
                    return true
                }
                ancestor = current.superview
            }
            return false
        }
        /// The frame's leading edge and its vertical extent are inside the column.
        func begins(_ frame: CGRect, inside column: CGRect) -> Bool {
            frame.minX >= column.minX - 1 && frame.minX < column.maxX
                && frame.minY >= column.minY - 1 && frame.maxY <= column.maxY + 1
        }
    }

    @MainActor
    private final class Host {
        let window: NSWindow
        let view: NSHostingView<AnyView>
        init<V: View>(_ root: V, width: CGFloat, height: CGFloat, language: String) {
            let size = CGSize(width: width, height: height)
            view = NSHostingView(rootView: AnyView(root.environment(\.inspectsConversationGeometry, true)
                .environment(\.locale, Locale(identifier: language))
                .environment(\.colorScheme, .dark)
                .frame(width: width, height: height, alignment: .topLeading)
                .background(LLMiniUI.surfaceBase)))
            window = NSWindow(contentRect: CGRect(origin: .init(x: -2000, y: -2000), size: size),
                styleMask: [.borderless], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.appearance = NSAppearance(named: .darkAqua)
            window.contentView = view
            view.frame = CGRect(origin: .zero, size: size)
        }
        var views: [NSView] {
            func descendants(_ root: NSView) -> [NSView] { root.subviews.flatMap { [$0] + descendants($0) } }
            return descendants(view)
        }
        func layout() { view.layoutSubtreeIfNeeded(); window.displayIfNeeded() }
        func settle() async throws {
            layout()
            try await Task.sleep(for: .milliseconds(350))
            layout()
        }
        func close() { window.contentView = nil; window.close() }
        func frame(_ id: String) throws -> CGRect {
            try XCTUnwrap(frames(id).first, id)
        }
        func frames(_ id: String) -> [CGRect] {
            views.filter { $0.identifier?.rawValue == "conversation.geometry." + id }
                .map { view.convert($0.bounds, from: $0) }
        }
        func checkInside(_ rect: CGRect, file: StaticString = #filePath, line: UInt = #line) {
            XCTAssertGreaterThan(rect.width, 0, file: file, line: line)
            XCTAssertTrue(view.bounds.insetBy(dx: -1, dy: -1).contains(rect), "\(rect) vs \(view.bounds)", file: file, line: line)
        }
        func inside(_ id: String, file: StaticString = #filePath, line: UInt = #line) throws {
            checkInside(try frame(id), file: file, line: line)
        }
        func checkHorizontalDescendants() {
            for child in views where child.bounds.width > 0 && !child.isHiddenOrHasHiddenAncestor {
                let rect = view.convert(child.bounds, from: child)
                XCTAssertGreaterThanOrEqual(rect.minX, -1, "\(type(of: child)) \(rect)")
                XCTAssertLessThanOrEqual(rect.maxX, view.bounds.maxX + 1, "\(type(of: child)) \(rect)")
            }
        }
    }
}
