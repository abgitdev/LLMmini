import CryptoKit
import Darwin
import Foundation

/// Images of sent and queued messages. An image is taken into its chat's
/// folder when the message is accepted and stays there for the life of the
/// chat: only deleting the chat, discarding a temporary chat or Erase All
/// removes it. Nothing here expires and no size ceiling evicts it.
///
/// `<root>/<chat id>/<SHA-256 of the bytes>/<file name>`: the same image is
/// stored once per chat and keeps the name it was attached under.
final class ChatImageStore: @unchecked Sendable {
    static let shared = ChatImageStore(rootURL: AgentAttachmentStore.location("ChatImages", testHost: "chat-image-tests"))

    /// What a message keeps of the input accepted for it.
    struct Kept: Sendable {
        /// Where the message finds its images.
        let images: [URL]
        /// The accepted input, reading the same copies.
        let input: PreparedAttachmentInput?
        /// The files the images came from, when a paste or a dropped promise
        /// imported them into the attachment store.
        var sources: [URL] = []

        /// Once the message or queued turn that reads the chat's copies is
        /// saved, a pasted image's own file is not needed any more. Until
        /// then a refused send leaves the draft able to try again.
        func releaseImportedSources() {
            for source in sources { AgentAttachmentStore.shared.removeImported(source) }
        }
    }

    let rootURL: URL
    private let lock = NSLock()
    init(rootURL: URL) { self.rootURL = rootURL.standardizedFileURL }

    static func isContentHash(_ name: String) -> Bool {
        name.utf8.count == 64 && name.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) }
    }

    /// True for a file in a chat's folder; with `chatID`, in that chat's folder.
    func contains(_ url: URL, chatID: UUID? = nil) -> Bool {
        let hash = url.standardizedFileURL.deletingLastPathComponent()
        let chat = hash.deletingLastPathComponent()
        guard chat.deletingLastPathComponent().path == rootURL.path,
              Self.isContentHash(hash.lastPathComponent) else { return false }
        if let chatID { return chat.lastPathComponent == chatID.uuidString.lowercased() }
        return UUID(uuidString: chat.lastPathComponent) != nil
    }

    /// Makes the images of a message that is being sent or queued the chat's
    /// own. Prepared input hands over the private copies it already made, so
    /// no image bytes are read here; a message sent without it is copied.
    func keep(_ images: [URL], accepted input: PreparedAttachmentInput?, chatID: UUID) throws -> Kept {
        guard let input, input.snapshot.images.count == images.count else {
            let kept = try images.map { try copy($0, named: $0.lastPathComponent, chatID: chatID) }
            return Kept(images: kept, input: input, sources: images)
        }
        let bindings = try input.snapshot.images.map { try keep($0, chatID: chatID) }
        return Kept(images: bindings.map(\.url),
                    input: .init(snapshot: input.snapshot.replacingImages(bindings), documentPaths: input.documentPaths),
                    sources: bindings.compactMap { $0.originalPath.map(URL.init(fileURLWithPath:)) })
    }

    private func keep(_ binding: AgentAttachmentSnapshot.FileBinding,
                      chatID: UUID) throws -> AgentAttachmentSnapshot.FileBinding {
        guard !contains(binding.url, chatID: chatID) else { return binding }
        let source = binding.originalPath ?? binding.path
        let name = URL(fileURLWithPath: source).lastPathComponent
        let kept: URL?
        if let hash = AgentAttachmentStore.shared.contentHash(ofOwnedCopy: binding) {
            kept = try take(binding, hash: hash, named: name, chatID: chatID)
        } else if FileManager.default.fileExists(atPath: binding.path) {
            kept = try copy(binding.url, named: name, chatID: chatID)
        } else {
            kept = nil
        }
        // Accepted media can be lost before its turn starts; the turn then runs without it.
        guard let kept else { return binding }
        return .init(url: kept, identity: try BoundedFileReader.identity(at: kept), originalPath: source)
    }

    /// Takes over the private copy made when the input was prepared: a rename
    /// on one volume. Nil when that copy is gone and the chat has no other.
    private func take(_ binding: AgentAttachmentSnapshot.FileBinding, hash: String, named name: String,
                      chatID: UUID) throws -> URL? {
        try lock.withLock {
            let directory = try prepareLocked(chatID: chatID, hash: hash)
            if let stored = try storedFile(in: directory) {
                // The chat already holds these bytes; idle pruning removes whatever this leaves.
                try? AgentAttachmentStore.shared.release(ownedCopy: binding, to: nil)
                return stored
            }
            guard FileManager.default.fileExists(atPath: binding.path) else {
                _ = Darwin.rmdir(directory.path)
                return nil
            }
            let destination = directory.appendingPathComponent(Self.fileName(name))
            try AgentAttachmentStore.shared.release(ownedCopy: binding, to: destination)
            return destination
        }
    }

    /// Copies an image the attachment store holds no private copy of: a
    /// message sent again, or one sent without prepared input.
    private func copy(_ source: URL, named name: String, chatID: UUID) throws -> URL {
        guard !contains(source, chatID: chatID) else { return source.standardizedFileURL }
        let data = try BoundedFileReader.completeData(at: source, maximumBytes: AttachmentPolicy.maxImageBytes)
        // The file may have changed since it was attached; keep only what the composer accepts.
        guard AttachmentPolicy.imageDataIsAllowed(data) else { throw POSIXError(.EFBIG) }
        let hash = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        return try lock.withLock {
            let directory = try prepareLocked(chatID: chatID, hash: hash)
            if let stored = try storedFile(in: directory) { return stored }
            // A file appears under its hash only once it is complete.
            let partial = directory.deletingLastPathComponent().appendingPathComponent(UUID().uuidString + ".partial")
            let output = Darwin.open(partial.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
            guard output >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
            defer { Darwin.close(output); try? FileManager.default.removeItem(at: partial) }
            try FileHandle(fileDescriptor: output, closeOnDealloc: false).write(contentsOf: data)
            guard fsync(output) == 0 else { throw POSIXError(.EIO) }
            let destination = directory.appendingPathComponent(Self.fileName(name))
            try FileManager.default.moveItem(at: partial, to: destination)
            return destination
        }
    }

    /// The attached file's own name as one path component the volume accepts.
    private static func fileName(_ name: String) -> String {
        let cleaned = AgentAttachmentStore.importFileName(name)
        guard cleaned.utf8.count > 200 else { return cleaned }
        let ext = URL(fileURLWithPath: cleaned).pathExtension
        return ext.isEmpty || ext.utf8.count > 16 ? "image" : "image." + ext
    }

    private func prepareLocked(chatID: UUID, hash: String) throws -> URL {
        _ = try WorkspaceRootValidator.validatedDirectory(rootURL.deletingLastPathComponent())
        let chat = rootURL.appendingPathComponent(chatID.uuidString.lowercased(), isDirectory: true)
        let directory = chat.appendingPathComponent(hash, isDirectory: true)
        for folder in [rootURL, chat, directory] {
            guard Darwin.mkdir(folder.path, 0o700) == 0 || errno == EEXIST else {
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            _ = try WorkspaceRootValidator.validatedDirectory(folder)
        }
        return directory
    }

    private func storedFile(in directory: URL) throws -> URL? {
        try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
            .first { (try? BoundedFileReader.identity(at: $0)) != nil }
    }

    func delete(chatID: UUID) throws {
        try lock.withLock { try removeLocked(rootURL.appendingPathComponent(chatID.uuidString.lowercased(), isDirectory: true)) }
    }

    /// Erase All: every chat's images, and anything else left in the folder.
    func clearAll() throws {
        try lock.withLock { for entry in try entriesLocked() { try removeLocked(entry) } }
    }

    /// Folders whose chat no longer exists: a temporary chat lost with its
    /// process, or a chat whose row never reached the store.
    func removeOrphans(retaining chats: Set<UUID>) throws {
        try lock.withLock {
            for entry in try entriesLocked() {
                guard let chat = UUID(uuidString: entry.lastPathComponent), !chats.contains(chat) else { continue }
                try removeLocked(entry)
            }
        }
    }

    private func entriesLocked() throws -> [URL] {
        guard FileManager.default.fileExists(atPath: rootURL.path) else { return [] }
        _ = try WorkspaceRootValidator.validatedDirectory(rootURL)
        return try FileManager.default.contentsOfDirectory(at: rootURL, includingPropertiesForKeys: nil)
    }

    private func removeLocked(_ entry: URL) throws {
        // Neither call follows a link, so removal never leaves the store.
        guard (try? FileManager.default.attributesOfItem(atPath: entry.path)) != nil else { return }
        _ = try WorkspaceRootValidator.validatedDirectory(rootURL)
        try FileManager.default.removeItem(at: entry)
    }
}
