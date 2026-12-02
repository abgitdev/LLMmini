import AppKit
import MLXLMCommon
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

/// A sent image is kept with its chat and leaves only with it. The chats run
/// on a scripted engine: no model is loaded and nothing leaves the fixture.
@MainActor
final class ChatImageRetentionTests: XCTestCase {
    private final class Passes: @unchecked Sendable {
        private let lock = NSLock()
        private var storage: [[String]] = []
        func record(_ images: [String]) { lock.withLock { storage.append(images) } }
        var all: [[String]] { lock.withLock { storage } }
    }

    private struct Chat {
        let store: ChatStore
        let thread: ChatThread
        let controller: ChatController
        let runtime: RuntimeCoordinator
        let passes: Passes

        var userMessages: [StoredMessage] { thread.sortedMessages.filter(\.isUser) }
        var folder: URL {
            ChatImageStore.shared.rootURL.appendingPathComponent(thread.id.uuidString.lowercased(), isDirectory: true)
        }
        /// Every image file the chat holds.
        var storedImages: [URL] {
            let hashes = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
            return hashes.flatMap { (try? FileManager.default.contentsOfDirectory(at: $0, includingPropertiesForKeys: nil)) ?? [] }
        }
    }

    // SwiftData can keep SQLite handles past a test; the fixture root is swept by a later run.
    private var root: URL!

    override func setUpWithError() throws {
        root = TestFixtureDirectory.root.appendingPathComponent("ChatImageRetention-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root.appendingPathComponent("workspace"), withIntermediateDirectories: true)
    }

    private func makeStore() throws -> ChatStore {
        try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"), chatImages: .shared)
    }

    private func makeChat(in store: ChatStore, mode: ChatStorageMode = .local, agent: Bool = false) throws -> Chat {
        let thread = try store.createThread(mode: mode)
        thread.thinkingEnabled = false
        thread.agentInstructionsEnabled = false
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = false
        if agent {
            thread.agentMode = true
            thread.projectContextEnabled = true
            thread.projectPath = root.appendingPathComponent("workspace").path
            thread.workspaceAccessMode = .trustReads
        }
        try thread.modelContext?.save()
        let model = DiscoveredModel(name: "Chat image test", inspection: .init(
            canonicalURL: root.appendingPathComponent("synthetic-model"),
            format: .mlxSafetensors, architecture: "qwen3_5", kind: .vlm,
            capabilities: .init(visionInput: .declared, videoInput: .declared, toolCalling: .declared),
            weightLayout: .single("model.safetensors"), sizeBytes: 1,
            incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        let engine = LLMEngine()
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        let passes = Passes()
        engine._installMLXFullHistoryTestingRuntime { _, messages, _ in
            passes.record(messages.flatMap { message in
                message.images.map { if case .url(let url) = $0 { return url.path }; return "decoded" }
            })
            return AsyncThrowingStream { continuation in
                continuation.yield(.chunk("Done."))
                continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 16, generationTokenCount: 2,
                    promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
                continuation.finish()
            }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let chat = Chat(store: store, thread: thread, controller: ChatController(persistence: store.persistence),
                        runtime: runtime, passes: passes)
        addTeardownBlock { @MainActor in
            await chat.controller.pauseAndWait(using: runtime)
            await engine.unload()
        }
        return chat
    }

    private func finish(_ chat: Chat, file: StaticString = #filePath, line: UInt = #line) async throws {
        for _ in 0..<1_000 where chat.controller.isActive(thread: chat.thread) {
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        XCTAssertFalse(chat.controller.isActive(thread: chat.thread), "The run did not finish", file: file, line: line)
    }

    /// A small image; each shade is a different file. Only a device color can be written into a bitmap.
    private func pngData(shade: Int) throws -> Data {
        let rep = try XCTUnwrap(NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 16, pixelsHigh: 12,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0))
        let fill = NSColor(deviceHue: CGFloat(shade) / 16, saturation: 1, brightness: 1, alpha: 1)
        for x in 0..<16 { for y in 0..<12 { rep.setColor(fill, atX: x, y: y) } }
        return try XCTUnwrap(rep.representation(using: .png, properties: [:]))
    }

    private func png(shade: Int, named name: String) throws -> URL {
        let url = root.appendingPathComponent(name)
        try pngData(shade: shade).write(to: url)
        return url
    }

    private func exists(_ url: URL) -> Bool { FileManager.default.fileExists(atPath: url.path) }

    private func permissions(_ url: URL) throws -> Int {
        try XCTUnwrap(FileManager.default.attributesOfItem(atPath: url.path)[.posixPermissions] as? NSNumber).intValue
    }

    private var afterRetention: Date { Date().addingTimeInterval(AgentAttachmentStore.retentionSeconds + 60) }

    // MARK: - The store

    func testCopyIsPrivateNamedAndStoredOncePerChat() throws {
        let store = ChatImageStore(rootURL: root.appendingPathComponent("ChatImages"))
        let first = try png(shade: 0, named: "Screenshot one.png")
        let same = try png(shade: 0, named: "Same bytes.png")
        let other = try png(shade: 1, named: "other.png")
        let chat = UUID(), secondChat = UUID()

        let kept = try store.keep([first, same, other], accepted: nil, chatID: chat)
        XCTAssertEqual(kept.images[0], kept.images[1], "Identical bytes are one file in a chat")
        XCTAssertNotEqual(kept.images[0], kept.images[2])
        XCTAssertEqual(kept.images[0].lastPathComponent, "Screenshot one.png")
        XCTAssertEqual(try Data(contentsOf: kept.images[0]), try Data(contentsOf: first))
        XCTAssertTrue(kept.images.allSatisfy { store.contains($0, chatID: chat) })
        XCTAssertFalse(store.contains(kept.images[0], chatID: secondChat))
        XCTAssertFalse(store.contains(first))

        let hashFolder = kept.images[0].deletingLastPathComponent(), chatFolder = hashFolder.deletingLastPathComponent()
        XCTAssertTrue(ChatImageStore.isContentHash(hashFolder.lastPathComponent))
        XCTAssertEqual(chatFolder.lastPathComponent, chat.uuidString.lowercased())
        for folder in [store.rootURL, chatFolder, hashFolder] { XCTAssertEqual(try permissions(folder), 0o700) }
        XCTAssertEqual(try permissions(kept.images[0]), 0o600)

        // Sending the stored copy again, as regenerate and edit do, stores nothing new.
        XCTAssertEqual(try store.keep([kept.images[0]], accepted: nil, chatID: chat).images, [kept.images[0]])
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: chatFolder.path).count, 2)

        let elsewhere = try store.keep([first], accepted: nil, chatID: secondChat).images[0]
        XCTAssertNotEqual(elsewhere, kept.images[0], "Another chat owns its own copy")
        try store.delete(chatID: chat)
        XCTAssertFalse(exists(chatFolder))
        XCTAssertTrue(exists(elsewhere))

        // A name near the volume's limit gives way to a plain one instead of failing the send.
        let long = try png(shade: 2, named: String(repeating: "画", count: 80) + ".png")
        XCTAssertEqual(try store.keep([long], accepted: nil, chatID: secondChat).images[0].lastPathComponent, "image.png")
    }

    func testImageAboveTheAttachmentLimitIsRefused() throws {
        let store = ChatImageStore(rootURL: root.appendingPathComponent("ChatImages"))
        let large = root.appendingPathComponent("large.png")
        XCTAssertTrue(FileManager.default.createFile(atPath: large.path, contents: nil))
        let handle = try FileHandle(forWritingTo: large)
        try handle.truncate(atOffset: UInt64(AttachmentPolicy.maxImageBytes + 1)); try handle.close()
        XCTAssertThrowsError(try store.keep([large], accepted: nil, chatID: UUID()))
        XCTAssertFalse(exists(store.rootURL))
    }

    func testPreparedInputHandsOverItsPrivateCopyInsteadOfCopyingAgain() async throws {
        let store = ChatImageStore(rootURL: root.appendingPathComponent("ChatImages"))
        let image = try png(shade: 2, named: "Prepared.png"), chat = UUID()
        let input = try await PreparedAttachmentInput.capture(images: [image, image], videos: [], documents: [])
        let privateCopy = try XCTUnwrap(input.snapshot.images.first)
        XCTAssertTrue(exists(privateCopy.url))

        let kept = try store.keep([image, image], accepted: input, chatID: chat)
        let stored = try XCTUnwrap(kept.images.first)
        XCTAssertEqual(kept.images, [stored, stored])
        XCTAssertTrue(store.contains(stored, chatID: chat))
        XCTAssertEqual(stored.lastPathComponent, "Prepared.png")
        XCTAssertEqual(try BoundedFileReader.identity(at: stored).inode, privateCopy.inode, "The copy was renamed, not read")
        XCTAssertFalse(exists(privateCopy.url.deletingLastPathComponent()), "Nothing of the task copy is left to expire")

        let accepted = try XCTUnwrap(kept.input)
        XCTAssertEqual(accepted.snapshot.imageURLs, kept.images)
        XCTAssertEqual(accepted.snapshot.availableImages.count, 2)
        XCTAssertTrue(accepted.matches(images: kept.images, videos: [], documents: []))
        XCTAssertTrue(accepted.matches(images: [image, image], videos: [], documents: []))
        try await accepted.validateFresh()
        XCTAssertEqual(try PreparedAttachmentInput.decode(accepted.encoded()), accepted)
        try accepted.snapshot.removeOwnedCopies()
        XCTAssertTrue(exists(stored), "Retiring a task never removes a chat's image")

        // The same image sent again in this chat is still stored once.
        let again = try await PreparedAttachmentInput.capture(images: [image], videos: [], documents: [])
        XCTAssertEqual(try store.keep([image], accepted: again, chatID: chat).images, [stored])
        XCTAssertFalse(exists(try XCTUnwrap(again.snapshot.imageURLs.first)))
    }

    func testAcceptedImageLostBeforeItsTurnDoesNotStopTheTurn() async throws {
        let store = ChatImageStore(rootURL: root.appendingPathComponent("ChatImages"))
        let image = try png(shade: 3, named: "Lost.png")
        let input = try await PreparedAttachmentInput.capture(images: [image], videos: [], documents: [])
        try input.snapshot.removeOwnedCopies()
        let kept = try store.keep([image], accepted: input, chatID: UUID())
        XCTAssertEqual(kept.input, input)
        XCTAssertEqual(kept.input?.snapshot.availableImages.count, 0)
    }

    func testDeleteEraseAllAndOrphanSweepRemoveWholeChats() throws {
        let store = ChatImageStore(rootURL: root.appendingPathComponent("ChatImages"))
        let image = try png(shade: 4, named: "image.png")
        let chats = [UUID(), UUID(), UUID()]
        let stored = try chats.map { try store.keep([image], accepted: nil, chatID: $0).images[0] }

        try store.removeOrphans(retaining: [chats[0], chats[1]])
        XCTAssertEqual(stored.map(exists), [true, true, false])
        try store.delete(chatID: chats[0])
        try store.delete(chatID: chats[0])
        XCTAssertEqual(stored.map(exists), [false, true, false])
        try store.clearAll()
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: store.rootURL.path), [])
        try store.clearAll()
    }

    func testIdlePruningLeavesChatImagesAndRemovesUnsentImports() throws {
        let attachments = AgentAttachmentStore(rootURL: root.appendingPathComponent("Attachments"))
        let images = ChatImageStore(rootURL: root.appendingPathComponent("ChatImages"))
        let unsent = try attachments.importData(try pngData(shade: 5), named: "Unsent draft.png")
        let sentSource = try attachments.importData(try pngData(shade: 6), named: "Sent.png")
        let stored = try images.keep([sentSource], accepted: nil, chatID: UUID()).images[0]

        attachments.pruneExpired(now: afterRetention)
        XCTAssertFalse(exists(unsent))
        XCTAssertFalse(exists(sentSource), "The import of a sent image expires like any other")
        XCTAssertTrue(exists(stored))
        XCTAssertEqual(stored.lastPathComponent, "Sent.png")
    }

    // MARK: - Sending

    func testPastedImageSentInChatModeStaysAfterItsImportExpires() async throws {
        let chat = try makeChat(in: makeStore())
        let pasted = try AgentAttachmentStore.shared.importData(try pngData(shade: 7), named: "Image 2026-11-18 10.00.00.png")
        let bytes = try Data(contentsOf: pasted)
        let prepared = try await chat.controller.prepareAttachmentInput(images: [pasted], videos: [], documents: [],
            thread: chat.thread, runtime: chat.runtime)
        let receipt = try XCTUnwrap(prepared)
        XCTAssertTrue(chat.controller.send(prompt: "What is on this screenshot?", images: [pasted], videos: [], docs: [],
            thread: chat.thread, runtime: chat.runtime, attachmentReceipt: receipt))
        try await finish(chat)

        let stored = URL(fileURLWithPath: try XCTUnwrap(chat.userMessages.first?.imagePaths.first))
        XCTAssertTrue(ChatImageStore.shared.contains(stored, chatID: chat.thread.id))
        XCTAssertEqual(stored.lastPathComponent, "Image 2026-11-18 10.00.00.png")
        XCTAssertEqual(chat.storedImages.map(\.path), [stored.path])
        XCTAssertEqual(chat.passes.all.count, 1)
        XCTAssertEqual(chat.thread.sortedMessages.last?.content, "Done.")

        AgentAttachmentStore.shared.pruneExpired(now: afterRetention)
        XCTAssertFalse(exists(pasted))
        XCTAssertEqual(try Data(contentsOf: stored), bytes)
        XCTAssertNotNil(AttachmentPolicy.thumbnail(at: stored, maximumPixelSize: 144))
    }

    /// A paste or a dropped file promise arrives as a file of its own in the
    /// attachment store. A pasted image leaves it as soon as the chat holds
    /// its own copy; a pasted document leaves with the chat that sent it when
    /// that chat is discarded, deleted or erased, not days later.
    func testPastedAttachmentsLeaveWithTheChatThatSentThem() async throws {
        let store = try makeStore()
        let temporary = try makeChat(in: store, mode: .temporary), deleted = try makeChat(in: store)
        let erased = try makeChat(in: store)
        var images: [URL] = [], documents: [URL] = []
        for (index, chat) in [temporary, deleted, erased].enumerated() {
            let image = try AgentAttachmentStore.shared.importData(try pngData(shade: 20 + index), named: "Pasted \(index).png")
            let document = try AgentAttachmentStore.shared.importData(Data("Private note \(index)".utf8), named: "Note \(index).txt")
            let receipt = try await chat.controller.prepareAttachmentInput(images: [image], videos: [], documents: [document],
                thread: chat.thread, runtime: chat.runtime)
            XCTAssertTrue(chat.controller.send(prompt: "What is on this screenshot?", images: [image], videos: [], docs: [document],
                thread: chat.thread, runtime: chat.runtime, attachmentReceipt: try XCTUnwrap(receipt)))
            try await finish(chat)
            XCTAssertEqual(chat.storedImages.count, 1)
            XCTAssertFalse(exists(image), "the pasted image stayed beside the chat's own copy")
            images.append(image); documents.append(document)
        }
        XCTAssertTrue(documents.allSatisfy(exists), "a document left before its chat")
        try store.discardTemporaryChats()
        XCTAssertFalse(exists(documents[0]), "a temporary chat's pasted document outlived the chat")
        _ = try store.delete([deleted.thread])
        XCTAssertFalse(exists(documents[1]), "a deleted chat's pasted document outlived the chat")
        XCTAssertTrue(exists(documents[2]), "another chat's pasted document went too")
        _ = try await store.eraseAllChats(includingManualMemoryFacts: false)
        XCTAssertFalse(exists(documents[2]), "Erase All left a pasted document")
    }

    func testAgentTaskReadsTheChatCopyAndKeepsItAfterTheTaskEnds() async throws {
        let chat = try makeChat(in: makeStore(), agent: true)
        let image = try png(shade: 8, named: "diagram.png")
        let prepared = try await chat.controller.prepareAttachmentInput(images: [image], videos: [], documents: [],
            thread: chat.thread, runtime: chat.runtime)
        let receipt = try XCTUnwrap(prepared)
        let taskCopy = try XCTUnwrap(receipt.snapshot.imageURLs.first)
        try FileManager.default.removeItem(at: image)
        XCTAssertTrue(chat.controller.send(prompt: "Describe the diagram.", images: [image], videos: [], docs: [],
            thread: chat.thread, runtime: chat.runtime, attachmentReceipt: receipt))
        try await finish(chat)

        let stored = try XCTUnwrap(chat.userMessages.first?.imagePaths.first)
        XCTAssertTrue(ChatImageStore.shared.contains(URL(fileURLWithPath: stored), chatID: chat.thread.id))
        XCTAssertEqual(chat.thread.runRecords.first?.status, .completed)
        XCTAssertEqual(chat.thread.runRecords.first?.runtimeState?.attachmentSnapshotStorage?.imageURLs.map(\.path), [stored])
        XCTAssertTrue(chat.passes.all.allSatisfy { $0.count == 1 }, "every pass received the image: \(chat.passes.all)")
        XCTAssertFalse(chat.passes.all.isEmpty)
        XCTAssertFalse(exists(taskCopy))
        XCTAssertTrue(FileManager.default.fileExists(atPath: stored), "A finished task leaves the chat's image in place")
    }

    func testQueuedImageWaitsInItsChatAndIsSentFromThere() async throws {
        let chat = try makeChat(in: makeStore())
        let image = try png(shade: 9, named: "queued.png")
        let prepared = try await chat.controller.prepareAttachmentInput(images: [image], videos: [], documents: [],
            thread: chat.thread, runtime: chat.runtime)
        XCTAssertTrue(chat.controller.enqueue(prompt: "Look at this later.", images: [image], videos: [], docs: [],
            scheduledFor: nil, disposition: .afterCurrentRun, thread: chat.thread, runtime: chat.runtime,
            attachmentReceipt: try XCTUnwrap(prepared)))
        let turn = try XCTUnwrap(chat.thread.queuedTurns.first)
        let stored = try XCTUnwrap(turn.imagePaths.first)
        XCTAssertTrue(ChatImageStore.shared.contains(URL(fileURLWithPath: stored), chatID: chat.thread.id))
        let saved = try PreparedAttachmentInput.decode(try XCTUnwrap(turn.attachmentReceiptData))
        XCTAssertEqual(saved.snapshot.imageURLs.map(\.path), [stored])

        try FileManager.default.removeItem(at: image)
        AgentAttachmentStore.shared.pruneExpired(now: afterRetention)
        let started = await chat.controller.processNextQueuedTurnWithProjectAccess(in: chat.thread, runtime: chat.runtime)
        XCTAssertTrue(started)
        try await finish(chat)
        XCTAssertNotNil(turn.admittedRunID)
        XCTAssertEqual(chat.userMessages.map(\.imagePaths), [[stored]])
        XCTAssertEqual(chat.storedImages.map(\.path), [stored])
        XCTAssertEqual(chat.thread.sortedMessages.last?.content, "Done.")
    }

    func testRegenerateAndEditReuseTheStoredCopy() async throws {
        let chat = try makeChat(in: makeStore())
        let image = try png(shade: 10, named: "replayed.png")
        XCTAssertTrue(chat.controller.send(prompt: "First wording", images: [image], videos: [], docs: [],
            thread: chat.thread, runtime: chat.runtime))
        try await finish(chat)
        let stored = try XCTUnwrap(chat.userMessages.first?.imagePaths.first)
        try FileManager.default.removeItem(at: image)

        XCTAssertTrue(chat.controller.regenerateLastResponse(in: chat.thread, runtime: chat.runtime))
        try await finish(chat)
        XCTAssertEqual(chat.userMessages.map(\.imagePaths), [[stored]])

        let message = try XCTUnwrap(chat.userMessages.first)
        XCTAssertTrue(chat.controller.editAndRegenerate(message, replacementPrompt: "Second wording",
            in: chat.thread, runtime: chat.runtime))
        try await finish(chat)
        XCTAssertEqual(chat.userMessages.map(\.content), ["Second wording"])
        XCTAssertEqual(chat.userMessages.map(\.imagePaths), [[stored]])
        XCTAssertEqual(chat.storedImages.map(\.path), [stored])
        XCTAssertEqual(chat.passes.all.count, 3)
    }

    /// A pasted image and document used more than once: queued and sent
    /// later, regenerated, edited and sent again. Every later use reads the
    /// chat's own copy (image) or the document the chat still holds; the
    /// pasted image's own file goes only once a message or turn holds it.
    /// Compare and Council take no attachments at all.
    func testPastedAttachmentsStayUsableForEveryLaterUse() async throws {
        let chat = try makeChat(in: makeStore())
        let image = try AgentAttachmentStore.shared.importData(try pngData(shade: 30), named: "Pasted reuse.png")
        let document = try AgentAttachmentStore.shared.importData(Data("Reused note".utf8), named: "Reuse.txt")
        let receipt = try await chat.controller.prepareAttachmentInput(images: [image], videos: [], documents: [document],
            thread: chat.thread, runtime: chat.runtime)
        // The draft is validated again before it leaves (the composer does both).
        let second = try await chat.controller.prepareAttachmentInput(images: [image], videos: [], documents: [document],
            thread: chat.thread, runtime: chat.runtime)
        XCTAssertNotNil(second)
        XCTAssertTrue(exists(image), "preparing a draft must not consume the pasted file")
        XCTAssertTrue(chat.controller.enqueue(prompt: "Look at this later.", images: [image], videos: [], docs: [document],
            scheduledFor: nil, disposition: .afterCurrentRun, thread: chat.thread, runtime: chat.runtime,
            attachmentReceipt: try XCTUnwrap(receipt)))
        XCTAssertFalse(exists(image), "the queued turn holds the chat's copy")
        XCTAssertTrue(exists(document))
        let started = await chat.controller.processNextQueuedTurnWithProjectAccess(in: chat.thread, runtime: chat.runtime)
        XCTAssertTrue(started)
        try await finish(chat)
        let stored = try XCTUnwrap(chat.userMessages.first?.imagePaths.first)
        XCTAssertEqual(chat.userMessages.first?.docPaths, [document.path])
        XCTAssertTrue(chat.controller.regenerateLastResponse(in: chat.thread, runtime: chat.runtime))
        try await finish(chat)
        let message = try XCTUnwrap(chat.userMessages.first)
        XCTAssertTrue(chat.controller.editAndRegenerate(message, replacementPrompt: "Look again.", in: chat.thread, runtime: chat.runtime))
        try await finish(chat)
        XCTAssertEqual(chat.userMessages.map(\.imagePaths), [[stored]])
        XCTAssertTrue(exists(URL(fileURLWithPath: stored)) && exists(document))
        XCTAssertEqual(chat.passes.all.count, 3)
        XCTAssertTrue(chat.passes.all.allSatisfy { $0.count == 1 }, "every pass received the image: \(chat.passes.all)")
        XCTAssertFalse(PromptAttachmentPresentationPolicy.allowsAttachments(isCouncil: true))
    }

    // MARK: - Leaving with the chat

    func testDeletingAChatRemovesItsImagesAndNoOtherChats() async throws {
        let store = try makeStore()
        let deleted = try makeChat(in: store), kept = try makeChat(in: store)
        let image = try png(shade: 11, named: "shared.png")
        for chat in [deleted, kept] {
            XCTAssertTrue(chat.controller.send(prompt: "Keep this.", images: [image], videos: [], docs: [],
                thread: chat.thread, runtime: chat.runtime))
            try await finish(chat)
            XCTAssertEqual(chat.storedImages.count, 1)
        }
        let deletedFolder = deleted.folder
        _ = try store.delete([deleted.thread])
        XCTAssertFalse(exists(deletedFolder))
        XCTAssertEqual(kept.storedImages.count, 1)
        XCTAssertTrue(exists(image))
    }

    func testEraseAllRemovesEveryChatImage() async throws {
        let store = try makeStore()
        let local = try makeChat(in: store), archived = try makeChat(in: store)
        let image = try png(shade: 12, named: "erased.png")
        for chat in [local, archived] {
            XCTAssertTrue(chat.controller.send(prompt: "Erase this.", images: [image], videos: [], docs: [],
                thread: chat.thread, runtime: chat.runtime))
            try await finish(chat)
        }
        try store.archive([archived.thread])
        // A folder with no chat row is erased as well.
        _ = try ChatImageStore.shared.keep([image], accepted: nil, chatID: UUID())
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: ChatImageStore.shared.rootURL.path).count, 3)

        _ = try await store.eraseAllChats(includingManualMemoryFacts: false)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: ChatImageStore.shared.rootURL.path), [])
        XCTAssertTrue(store.threads.isEmpty && store.archivedThreads.isEmpty)
    }

    func testDiscardingTemporaryChatsRemovesTheirImagesOnly() async throws {
        let store = try makeStore()
        let temporary = try makeChat(in: store, mode: .temporary), local = try makeChat(in: store)
        let image = try png(shade: 6, named: "temporary.png")
        for chat in [temporary, local] {
            XCTAssertTrue(chat.controller.send(prompt: "Session only.", images: [image], videos: [], docs: [],
                thread: chat.thread, runtime: chat.runtime))
            try await finish(chat)
            XCTAssertEqual(chat.storedImages.count, 1)
        }
        let temporaryFolder = temporary.folder
        try store.discardTemporaryChats()
        XCTAssertFalse(exists(temporaryFolder))
        XCTAssertEqual(local.storedImages.count, 1)
    }

    func testOpeningTheStoreRemovesFoldersOfChatsThatNoLongerExist() async throws {
        let store = try makeStore()
        let chat = try makeChat(in: store)
        let image = try png(shade: 0, named: "kept.png")
        XCTAssertTrue(chat.controller.send(prompt: "Keep across launches.", images: [image], videos: [], docs: [],
            thread: chat.thread, runtime: chat.runtime))
        try await finish(chat)
        // What a temporary chat leaves behind when its process ends without discarding it.
        let lost = try ChatImageStore.shared.keep([image], accepted: nil, chatID: UUID()).images[0]
        try store.shutdown()

        let reopened = try makeStore()
        XCTAssertEqual(reopened.threads.map(\.id), [chat.thread.id])
        XCTAssertFalse(exists(lost.deletingLastPathComponent().deletingLastPathComponent()))
        XCTAssertEqual(chat.storedImages.count, 1)
    }

    // MARK: - Older messages

    private func mount<Content: View>(_ view: Content) -> NSHostingView<Content> {
        let host = NSHostingView(rootView: view)
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 420, height: 160), styleMask: [.titled],
                              backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = host
        window.setFrameOrigin(NSPoint(x: (NSScreen.screens.map { $0.frame.maxX }.max() ?? 2000) + 100, y: 100))
        window.orderFrontRegardless()
        host.layoutSubtreeIfNeeded()
        addTeardownBlock { @MainActor in window.contentView = nil; window.close() }
        return host
    }

    func testMessageWhoseImageFileIsGoneShowsThePlaceholder() async throws {
        let gone = root.appendingPathComponent("removed-before-this-build.png")
        let present = try png(shade: 1, named: "present.png")
        let notAnImage = root.appendingPathComponent("not-an-image.png")
        try Data("text".utf8).write(to: notAnImage)

        let lost = SentImageThumbnail.load(path: gone.path)
        XCTAssertNil(lost.image); XCTAssertTrue(lost.isMissing)
        let shown = SentImageThumbnail.load(path: present.path)
        XCTAssertNotNil(shown.image); XCTAssertFalse(shown.isMissing)
        let unreadable = SentImageThumbnail.load(path: notAnImage.path)
        XCTAssertNil(unreadable.image); XCTAssertFalse(unreadable.isMissing)

        let host = mount(HStack(spacing: 6) {
            BoundedAttachmentThumbnail(path: gone.path)
            BoundedAttachmentThumbnail(path: present.path)
        }.fixedSize())
        for _ in 0..<200 where host.fittingSize.width < 182 { try await Task.sleep(nanoseconds: 10_000_000) }
        XCTAssertEqual(host.fittingSize, NSSize(width: 104 + 6 + 72, height: 72), "The placeholder is a wider tile of the same height")
    }

    /// Writes the placeholder beside a present image. Opt-in: the output
    /// directory comes from the environment and must be a verification folder.
    func testMissingImagePlaceholderRenders() async throws {
        guard let output = ProcessInfo.processInfo.environment["LLMINI_N26_RENDER_OUTPUT"] else {
            throw XCTSkip("Placeholder renders require an output directory")
        }
        let directory = URL(fileURLWithPath: output, isDirectory: true)
        XCTAssertTrue(directory.path.contains("/.local/verification/"))
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let language = Bundle.main.preferredLocalizations.first ?? "en"
        let present = try png(shade: 1, named: "present.png")
        let specimen = VStack(alignment: .trailing, spacing: LLMiniUI.Space.md) {
            HStack(spacing: 6) {
                BoundedAttachmentThumbnail(path: root.appendingPathComponent("removed.png").path)
                BoundedAttachmentThumbnail(path: present.path)
            }
            Text(verbatim: language.hasPrefix("ru") ? "Что на этих снимках?" : "What is on these screenshots?")
                .font(LLMiniType.body).foregroundStyle(LLMiniUI.textPrimary)
                .padding(10).background(LLMiniUI.surfaceRaised, in: RoundedRectangle(cornerRadius: 10))
        }
        .padding(24)
        .frame(width: 420, height: 160, alignment: .trailing)
        .background(LLMiniUI.surfaceBase)
        let host = mount(specimen)
        try await Task.sleep(for: .milliseconds(400))
        host.layoutSubtreeIfNeeded()
        let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
        host.cacheDisplay(in: host.bounds, to: bitmap)
        try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
            .write(to: directory.appendingPathComponent("missing-image-\(language).png"))
    }
}
