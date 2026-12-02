import Foundation
import CryptoKit
import Darwin

/// The exact attachments accepted by one Agent task. Documents are frozen text;
/// visual media use bounded private copies when possible. Legacy and oversized
/// references are optional evidence: losing one must not stop the task.
struct AgentAttachmentSnapshot: Codable, Hashable, Sendable {
    static let maximumPathBytes = 4_096
    static let maximumSourceIDBytes = 4_096

    let sourceUserMessageID: String
    let images: [FileBinding]
    let videos: [FileBinding]
    let documentPromptBlock: String
    let documentCount: Int

    var imageURLs: [URL] { images.map(\.url) }
    var videoURLs: [URL] { videos.map(\.url) }
    var availableImages: [FileBinding] { images.filter { $0.isAvailable(maximumBytes: AttachmentPolicy.maxImageBytes) } }
    var availableVideos: [FileBinding] { videos.filter { $0.isAvailable(maximumBytes: AttachmentPolicy.maxVideoBytes) } }
    var unavailableMediaNote: String {
        availableImages.count == images.count && availableVideos.count == videos.count ? ""
            : "\n[Some attachments are no longer available. Continue the task without them.]"
    }
    static var unavailableMediaNotice: String {
        String(localized: "Some attachments are no longer available. The task will continue without them.")
    }

    func removeOwnedCopies() throws {
        try AgentAttachmentStore.shared.remove(bindings: images + videos)
    }
    var hasVisualMedia: Bool { !images.isEmpty || !videos.isEmpty }
    var isEmpty: Bool { !hasVisualMedia && documentPromptBlock.isEmpty }

    struct FileBinding: Codable, Hashable, Sendable {
        let path: String
        /// Display/matching provenance only; never reopened after capture.
        let originalPath: String?
        let device: Int64
        let inode: UInt64
        let size: Int64
        let modificationSeconds: Int64
        let modificationNanoseconds: Int64
        let changeSeconds: Int64
        let changeNanoseconds: Int64

        var url: URL { URL(fileURLWithPath: path) }

        init(url: URL, identity: RegularFileIdentity, originalPath: String? = nil) {
            self.originalPath = originalPath
            path = url.standardizedFileURL.path
            device = identity.device
            inode = identity.inode
            size = identity.size
            modificationSeconds = identity.modificationSeconds
            modificationNanoseconds = identity.modificationNanoseconds
            changeSeconds = identity.changeSeconds
            changeNanoseconds = identity.changeNanoseconds
        }

        fileprivate var identity: RegularFileIdentity {
            RegularFileIdentity(
                device: device,
                inode: inode,
                size: size,
                modificationSeconds: modificationSeconds,
                modificationNanoseconds: modificationNanoseconds,
                changeSeconds: changeSeconds,
                changeNanoseconds: changeNanoseconds
            )
        }

        fileprivate func isAvailable(maximumBytes: Int) -> Bool {
            (try? validate(maximumBytes: maximumBytes)) != nil
        }

        fileprivate func validate(maximumBytes: Int) throws {
            guard AgentAttachmentSnapshot.isValidPath(path),
                  originalPath.map(AgentAttachmentSnapshot.isValidPath) ?? true,
                  inode > 0, size >= 0, size <= Int64(maximumBytes),
                  (0..<1_000_000_000).contains(modificationNanoseconds),
                  (0..<1_000_000_000).contains(changeNanoseconds) else {
                throw SnapshotError.corruptSnapshot
            }
            let current: RegularFileIdentity
            do {
                current = try BoundedFileReader.identity(at: url)
            } catch {
                throw SnapshotError.missingOrUnreadable(url.lastPathComponent)
            }
            guard identity.matchesContents(of: current) else {
                throw SnapshotError.changed(url.lastPathComponent)
            }
        }
    }

    static func capture(
        sourceUserMessageID: String,
        images: [URL],
        videos: [URL],
        documents: [URL],
        reusingDocumentPromptBlock: String? = nil
    ) async throws -> Self {
        let worker = Task.detached(priority: .userInitiated) {
            try await captureOnWorker(sourceUserMessageID: sourceUserMessageID, images: images, videos: videos,
                documents: documents, reusingDocumentPromptBlock: reusingDocumentPromptBlock)
        }
        return try await withTaskCancellationHandler { try await worker.value } onCancel: { worker.cancel() }
    }

    private static func captureOnWorker(sourceUserMessageID: String, images: [URL], videos: [URL], documents: [URL],
                                        reusingDocumentPromptBlock: String?) async throws -> Self {
        try Task.checkCancellation()
        guard isValidSourceID(sourceUserMessageID) else {
            throw SnapshotError.corruptSnapshot
        }
        if let reusingDocumentPromptBlock,
           !FileTextExtractor.isValidPromptBlock(reusingDocumentPromptBlock) {
            throw SnapshotError.corruptSnapshot
        }
        // A frozen block is already the accepted document input. Its former
        // paths may no longer exist and must never be used to rebuild it.
        let reusedBlock = reusingDocumentPromptBlock.flatMap { $0.isEmpty ? nil : $0 }
        let sourceDocuments = reusedBlock == nil ? documents : []
        let acceptedDocumentCount = reusedBlock == nil
            ? documents.count : max(1, documents.count)
        guard images.count <= AttachmentPolicy.maxImageCount,
              videos.count <= AttachmentPolicy.maxVideoCount,
              acceptedDocumentCount <= AttachmentPolicy.maxDocumentCount,
              images.count + videos.count + acceptedDocumentCount <= AttachmentPolicy.maxTotalCount else {
            throw SnapshotError.unsupported("Too many attachments for one Agent task.")
        }
        let sourceImages = try images.map(captureBinding)
        let sourceVideos = try videos.map(captureBinding)
        let documentBindings = try sourceDocuments.map(captureBinding)
        if let error = try await AttachmentPolicy.validationError(
            images: images, videos: videos, documents: sourceDocuments
        ) {
            throw SnapshotError.unsupported(error)
        }
        let documentBlock: String
        if let reusedBlock {
            documentBlock = reusedBlock
        } else {
            documentBlock = try await FileTextExtractor.promptBlock(for: sourceDocuments)
        }
        try Task.checkCancellation()
        guard FileTextExtractor.isValidPromptBlock(documentBlock) else {
            throw SnapshotError.unsupported("Attached document text exceeds the Agent input limit.")
        }
        // Verify the source before accepting extraction; only the resulting
        // text must remain available after this point.
        for binding in documentBindings {
            try binding.validate(maximumBytes: AttachmentPolicy.maxDocumentBytes)
        }
        var remaining = AgentAttachmentStore.maximumTaskBytes
        let owner = UUID()
        var accepted = false
        defer { if !accepted { try? AgentAttachmentStore.shared.remove(owner: owner) } }
        let imageBindings = try sourceImages.map { try AgentAttachmentStore.shared.copy($0, owner: owner, remaining: &remaining) }
        let videoBindings = try sourceVideos.map { try AgentAttachmentStore.shared.copy($0, owner: owner, remaining: &remaining) }
        let snapshot = Self(
            sourceUserMessageID: sourceUserMessageID,
            images: imageBindings,
            videos: videoBindings,
            documentPromptBlock: documentBlock,
            documentCount: acceptedDocumentCount
        )
        // Capture is strict; non-fatal loss only applies once input was accepted.
        for binding in imageBindings { try binding.validate(maximumBytes: AttachmentPolicy.maxImageBytes) }
        for binding in videoBindings { try binding.validate(maximumBytes: AttachmentPolicy.maxVideoBytes) }
        try snapshot.validateSources()
        accepted = true
        return snapshot
    }

    /// Reject a malformed envelope, but treat lost/replaced visual evidence as
    /// unavailable after admission. No document is reopened or media decoded.
    func validateSources() throws {
        try Task.checkCancellation()
        guard Self.isValidSourceID(sourceUserMessageID),
              images.count <= AttachmentPolicy.maxImageCount,
              videos.count <= AttachmentPolicy.maxVideoCount,
              (0...AttachmentPolicy.maxDocumentCount).contains(documentCount),
              images.count + videos.count + documentCount <= AttachmentPolicy.maxTotalCount,
              FileTextExtractor.isValidPromptBlock(documentPromptBlock) else {
            throw SnapshotError.corruptSnapshot
        }
        for binding in images {
            try validateOptionalMedia(binding, maximumBytes: AttachmentPolicy.maxImageBytes)
        }
        for binding in videos {
            try validateOptionalMedia(binding, maximumBytes: AttachmentPolicy.maxVideoBytes)
        }
        AgentAttachmentStore.shared.touch(bindings: images + videos)
    }

    private func validateOptionalMedia(_ binding: FileBinding, maximumBytes: Int) throws {
        do { try binding.validate(maximumBytes: maximumBytes) }
        catch SnapshotError.missingOrUnreadable { return }
        catch SnapshotError.changed { return }
    }

    func validateSourcesAsync() async throws {
        let worker = Task.detached(priority: .userInitiated) { try validateSources() }
        try await withTaskCancellationHandler { try await worker.value } onCancel: { worker.cancel() }
        try Task.checkCancellation()
    }

    func bound(to sourceUserMessageID: String) -> Self {
        Self(sourceUserMessageID: sourceUserMessageID, images: images, videos: videos,
            documentPromptBlock: documentPromptBlock, documentCount: documentCount)
    }

    /// The same accepted input, reading its images from the chat's own copies.
    func replacingImages(_ images: [FileBinding]) -> Self {
        Self(sourceUserMessageID: sourceUserMessageID, images: images, videos: videos,
            documentPromptBlock: documentPromptBlock, documentCount: documentCount)
    }

    private static func captureBinding(_ url: URL) throws -> FileBinding {
        guard url.isFileURL, url.host == nil || url.host == "" || url.host == "localhost",
              isValidPath(url.standardizedFileURL.path) else {
            throw SnapshotError.unsupported("Attachments must be local files with a valid path.")
        }
        do {
            return FileBinding(url: url, identity: try BoundedFileReader.identity(at: url))
        } catch {
            throw SnapshotError.missingOrUnreadable(url.lastPathComponent)
        }
    }

    private static func isValidSourceID(_ value: String) -> Bool {
        !value.isEmpty && value.utf8.count <= maximumSourceIDBytes && !value.contains("\0")
    }

    private static func isValidPath(_ path: String) -> Bool {
        !path.isEmpty && path.hasPrefix("/") && !path.contains("\0")
            && path.utf8.count <= maximumPathBytes
            && URL(fileURLWithPath: path).standardizedFileURL.path == path
    }

    enum SnapshotError: Error, LocalizedError, Equatable {
        case missingOrUnreadable(String)
        case changed(String)
        case unsupported(String)
        case corruptSnapshot

        var errorDescription: String? {
            switch self {
            case .missingOrUnreadable(let name):
                return "Attached file \(name) is missing, unreadable, or no longer a regular file. Attach it again in a new task."
            case .changed(let name):
                return "Attached file \(name) changed after this task started. Attach it again in a new task."
            case .unsupported(let reason):
                return reason
            case .corruptSnapshot:
                return "This task has an invalid attachment snapshot. Start a new task and attach the files again."
            }
        }
    }
}

/// Input accepted by an asynchronous preparation. Documents are frozen once;
/// media use private copies or optional identity-bound references.
struct PreparedAttachmentInput: Codable, Hashable, Sendable {
    let snapshot: AgentAttachmentSnapshot
    /// Old frozen blocks may outlive their source paths. Revalidation checks
    /// their bounded text and media identities, never reopens old documents.
    let documentPaths: [String]
    static let maximumEncodedBytes = FileTextExtractor.maxPromptBlockBytes * 6 + 1_048_576

    static func capture(images: [URL], videos: [URL], documents: [URL]) async throws -> Self {
        if let error = try await AttachmentPolicy.validationError(images: images, videos: videos, documents: documents) {
            throw AgentAttachmentSnapshot.SnapshotError.unsupported(error)
        }
        return Self(snapshot: try await AgentAttachmentSnapshot.capture(sourceUserMessageID: UUID().uuidString,
            images: images, videos: videos, documents: documents), documentPaths: documents.map { $0.standardizedFileURL.path })
    }

    private var isValidEnvelope: Bool {
        snapshot.images.count <= AttachmentPolicy.maxImageCount && snapshot.videos.count <= AttachmentPolicy.maxVideoCount
            && documentPaths.count <= AttachmentPolicy.maxDocumentCount
            && snapshot.images.count + snapshot.videos.count + documentPaths.count <= AttachmentPolicy.maxTotalCount
            && documentPaths.count <= snapshot.documentCount && snapshot.documentCount <= AttachmentPolicy.maxDocumentCount
            && snapshot.images.count + snapshot.videos.count + snapshot.documentCount <= AttachmentPolicy.maxTotalCount
            && FileTextExtractor.isValidPromptBlock(snapshot.documentPromptBlock)
            && (snapshot.documentCount == 0) == snapshot.documentPromptBlock.isEmpty
            && !snapshot.sourceUserMessageID.isEmpty && !snapshot.sourceUserMessageID.contains("\0")
            && snapshot.sourceUserMessageID.utf8.count <= AgentAttachmentSnapshot.maximumSourceIDBytes
            && documentPaths.allSatisfy { $0.hasPrefix("/") && !$0.contains("\0")
                && $0.utf8.count <= AgentAttachmentSnapshot.maximumPathBytes
                && URL(fileURLWithPath: $0).standardizedFileURL.path == $0 }
    }

    func matches(images: [URL], videos: [URL], documents: [URL]) -> Bool {
        guard isValidEnvelope else { return false }
        return matches(snapshot.images, images)
            && matches(snapshot.videos, videos)
            && documentPaths == documents.map { $0.standardizedFileURL.path }
    }

    private func matches(_ bindings: [AgentAttachmentSnapshot.FileBinding], _ urls: [URL]) -> Bool {
        let paths = urls.map { $0.standardizedFileURL.path }
        return bindings.map(\.path) == paths || bindings.map { $0.originalPath ?? $0.path } == paths
    }

    func validateFresh() async throws {
        guard isValidEnvelope else {
            throw AgentAttachmentSnapshot.SnapshotError.corruptSnapshot
        }
        try await snapshot.validateSourcesAsync()
    }

    func encoded() throws -> Data {
        guard isValidEnvelope else { throw AgentAttachmentSnapshot.SnapshotError.corruptSnapshot }
        let data = try JSONEncoder().encode(self)
        guard data.count <= Self.maximumEncodedBytes else { throw AgentAttachmentSnapshot.SnapshotError.corruptSnapshot }
        return data
    }

    static func decode(_ data: Data) throws -> Self {
        guard data.count <= maximumEncodedBytes else { throw AgentAttachmentSnapshot.SnapshotError.corruptSnapshot }
        let result = try JSONDecoder().decode(Self.self, from: data)
        guard result.isValidEnvelope else { throw AgentAttachmentSnapshot.SnapshotError.corruptSnapshot }
        return result
    }
}

/// Controller-owned workers survive cancellation until blocked I/O returns.
/// Each request carries its own publication token, so cancelling an old chat
/// cannot revoke a newer request for another selected chat.
@MainActor
final class AttachmentReadPreparation {
    private final class Token { var cancelled = false }
    private struct Flight {
        let owner: ChatRuntimeIdentity
        let token: Token
        let worker: Task<PreparedAttachmentInput, Error>
    }
    private var flights: [UUID: Flight] = [:]
    private var joins: [UUID: Task<Void, Never>] = [:]
    private var drains = 0
    let read: @Sendable ([URL], [URL], [URL]) async throws -> PreparedAttachmentInput
    let validate: @Sendable (PreparedAttachmentInput) async throws -> Void
    var hasPending: Bool { !flights.isEmpty || !joins.isEmpty }

    init(read: @escaping @Sendable ([URL], [URL], [URL]) async throws -> PreparedAttachmentInput = {
        try await PreparedAttachmentInput.capture(images: $0, videos: $1, documents: $2)
    }, validate: @escaping @Sendable (PreparedAttachmentInput) async throws -> Void = { try await $0.validateFresh() }) {
        self.read = read; self.validate = validate
    }

    func prepare(owner: ChatRuntimeIdentity, images: [URL], videos: [URL], documents: [URL],
                 existing: PreparedAttachmentInput? = nil) async throws -> PreparedAttachmentInput {
        try Task.checkCancellation()
        guard drains == 0 else { throw CancellationError() }
        let identifier = UUID(), token = Token(), read = read, validate = validate
        let worker = Task.detached(priority: .userInitiated) {
            let input: PreparedAttachmentInput
            if let existing { input = existing }
            else { input = try await read(images, videos, documents) }
            try await validate(input)
            return input
        }
        flights[identifier] = .init(owner: owner, token: token, worker: worker)
        defer { flights[identifier] = nil }
        let result: PreparedAttachmentInput
        do { result = try await withTaskCancellationHandler { try await worker.value } onCancel: { worker.cancel() } }
        catch {
            guard !token.cancelled, !Task.isCancelled else { throw CancellationError() }
            throw error
        }
        guard !token.cancelled, !Task.isCancelled else { throw CancellationError() }
        return result
    }

    @discardableResult
    func cancelAndJoin(keeping owners: Set<ChatRuntimeIdentity> = []) -> Task<Void, Never> {
        let selected = flights.values.filter { !owners.contains($0.owner) }
        for flight in selected { flight.token.cancelled = true; flight.worker.cancel() }
        let pending = selected.map(\.worker), previous = Array(joins.values), identifier = UUID()
        guard !pending.isEmpty || !previous.isEmpty else { return Task {} }
        let task = Task { @MainActor in
            for join in previous { await join.value }
            for worker in pending { _ = await worker.result }
            joins[identifier] = nil
        }
        joins[identifier] = task
        return task
    }

    func cancelAndWait() async {
        drains += 1; defer { drains -= 1 }
        await cancelAndJoin().value
    }

    func cancelAndJoin(owner: ChatRuntimeIdentity) {
        cancelAndJoin(keeping: Set(flights.values.map(\.owner)).subtracting([owner]))
    }
}

/// Private media bytes are separate from Codable run records. The 100 MiB
/// per-file / 300 MiB per-task limits cover all eight admitted 32 MiB images;
/// videos above that budget retain the existing 512 MiB reference admission.
/// Seven-day idle retention matches PromptCache. A hard 3 GiB store ceiling
/// rejects new copies rather than evicting evidence from an active task.
/// The image of a sent message leaves this store for `ChatImageStore`, which
/// keeps it with its chat; what expires here is unsent drafts and task copies.
final class AgentAttachmentStore: @unchecked Sendable {
    static let maximumFileBytes: Int64 = 100 * 1_024 * 1_024
    static let maximumTaskBytes: Int64 = 300 * 1_024 * 1_024
    static let maximumStoreBytes: Int64 = 3 * 1_024 * 1_024 * 1_024
    static let retentionSeconds = AgentPromptCacheStore.retentionSeconds
    static let shared = AgentAttachmentStore(rootURL: location("Attachments", testHost: "attachment-tests"))

    /// A folder of attachment files beside the chat store, or its stand-in
    /// in the `.local` folder of an isolated test host.
    static func location(_ name: String, testHost: String) -> URL {
        if AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment) {
            // Follow the evidence-store convention: tests never open the owner profile.
            guard let evidence = ContextEvidenceArchive.directory else {
                preconditionFailure("Attachment tests require an isolated .local host")
            }
            return evidence.deletingLastPathComponent().appendingPathComponent("\(testHost)-\(ProcessInfo.processInfo.processIdentifier)")
        }
        return FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent(LocalChatStore.directoryName).appendingPathComponent(name)
    }

    let rootURL: URL
    private let lock = NSLock()
    init(rootURL: URL) { self.rootURL = rootURL.standardizedFileURL }

    func copy(_ source: AgentAttachmentSnapshot.FileBinding, owner: UUID,
              remaining: inout Int64) throws -> AgentAttachmentSnapshot.FileBinding {
        guard source.size <= Self.maximumFileBytes, source.size <= remaining else { return source }
        // A chat's own image already outlives every task in that chat.
        guard !ChatImageStore.shared.contains(source.url) else { return source }
        return try lock.withLock {
            let manager = FileManager.default
            try prepareRootLocked()
            let total = try storedBytes()
            guard source.size <= Self.maximumStoreBytes - total else { throw CocoaError(.fileWriteOutOfSpace) }
            let directory = rootURL.appendingPathComponent(owner.uuidString.lowercased(), isDirectory: true)
            guard Darwin.mkdir(directory.path, 0o700) == 0 || errno == EEXIST else {
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            _ = try WorkspaceRootValidator.validatedDirectory(directory)
            let input = try BoundedFileReader.openRegularFile(at: source.url)
            defer { Darwin.close(input) }
            let before = try BoundedFileReader.identity(fileDescriptor: input)
            guard source.identity.matchesContents(of: before) else {
                throw AgentAttachmentSnapshot.SnapshotError.changed(source.url.lastPathComponent)
            }
            try source.validate(maximumBytes: Int(Self.maximumFileBytes))
            let temporary = directory.appendingPathComponent(UUID().uuidString + ".partial")
            let output = Darwin.open(temporary.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
            guard output >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
            defer { Darwin.close(output); try? manager.removeItem(at: temporary) }
            var digest = SHA256(), copied: Int64 = 0
            var buffer = [UInt8](repeating: 0, count: 64 * 1_024)
            while true {
                try Task.checkCancellation()
                let count = buffer.withUnsafeMutableBytes { Darwin.read(input, $0.baseAddress, $0.count) }
                if count < 0 { if errno == EINTR { continue }; throw POSIXError(.EIO) }
                if count == 0 { break }
                copied += Int64(count)
                guard copied <= source.size else { throw AgentAttachmentSnapshot.SnapshotError.changed(source.url.lastPathComponent) }
                let chunk = Data(buffer.prefix(count))
                digest.update(data: chunk)
                try chunk.withUnsafeBytes { bytes in
                    var offset = 0
                    while offset < count {
                        let written = Darwin.write(output, bytes.baseAddress!.advanced(by: offset), count - offset)
                        if written < 0 { if errno == EINTR { continue }; throw POSIXError(.EIO) }
                        guard written > 0 else { throw POSIXError(.EIO) }
                        offset += written
                    }
                }
            }
            guard copied == source.size,
                  before.matchesContents(of: try BoundedFileReader.identity(fileDescriptor: input)) else {
                throw AgentAttachmentSnapshot.SnapshotError.changed(source.url.lastPathComponent)
            }
            try source.validate(maximumBytes: Int(Self.maximumFileBytes))
            guard fsync(output) == 0 else { throw POSIXError(.EIO) }
            let hash = digest.finalize().map { String(format: "%02x", $0) }.joined()
            let ext = source.url.pathExtension.lowercased().filter { $0.isASCII && ($0.isLetter || $0.isNumber) }.prefix(12)
            let destination = directory.appendingPathComponent(hash + (ext.isEmpty ? "" : "." + ext))
            // Duplicate bytes within a task share one private file.
            if manager.fileExists(atPath: destination.path) {
                _ = try BoundedFileReader.identity(at: destination)
            } else { try manager.moveItem(at: temporary, to: destination) }
            remaining -= copied
            try manager.setAttributes([.modificationDate: Date()], ofItemAtPath: directory.path)
            return .init(url: destination, identity: try BoundedFileReader.identity(at: destination), originalPath: source.path)
        }
    }

    private func prepareRootLocked() throws {
        _ = try WorkspaceRootValidator.validatedDirectory(rootURL.deletingLastPathComponent())
        guard Darwin.mkdir(rootURL.path, 0o700) == 0 || errno == EEXIST else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        _ = try WorkspaceRootValidator.validatedDirectory(rootURL)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: rootURL.path)
        try pruneLocked(now: .now)
    }

    /// Dropped file promises and pasted image data have no file of their own.
    /// Each import gets a private directory under the store's idle retention.
    func makeImportDirectory() throws -> URL {
        try lock.withLock {
            try prepareRootLocked()
            let directory = rootURL.appendingPathComponent(UUID().uuidString.lowercased(), isDirectory: true)
            guard Darwin.mkdir(directory.path, 0o700) == 0 else {
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            return directory
        }
    }

    func importData(_ data: Data, named name: String) throws -> URL {
        let directory = try makeImportDirectory()
        do {
            let stored = try lock.withLock { try storedBytes() }
            guard Int64(data.count) <= Self.maximumStoreBytes - stored else { throw CocoaError(.fileWriteOutOfSpace) }
            let destination = directory.appendingPathComponent(Self.importFileName(name))
            let output = Darwin.open(destination.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
            guard output >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
            defer { Darwin.close(output) }
            try FileHandle(fileDescriptor: output, closeOnDealloc: false).write(contentsOf: data)
            return destination
        } catch {
            removeImportDirectory(directory)
            throw error
        }
    }

    func removeImportDirectory(_ directory: URL) {
        lock.withLock {
            guard directory.deletingLastPathComponent().standardizedFileURL.path == rootURL.path,
                  UUID(uuidString: directory.lastPathComponent) != nil else { return }
            try? removeDirectory(directory)
        }
    }

    /// Removes the file a paste or a dropped promise was imported as, once
    /// nothing needs it: the chat holds its own copy, or the chat that sent
    /// it is gone. The folder goes with its last file. Anything that is not
    /// such a file (a private task copy, a file outside this store) stays.
    func removeImported(_ url: URL) {
        lock.withLock {
            let file = url.standardizedFileURL, directory = file.deletingLastPathComponent()
            let name = file.deletingPathExtension().lastPathComponent
            guard directory.deletingLastPathComponent().standardizedFileURL.path == rootURL.path,
                  UUID(uuidString: directory.lastPathComponent) != nil,
                  !ChatImageStore.isContentHash(name), file.pathExtension != "partial",
                  (try? WorkspaceRootValidator.validatedDirectory(rootURL)) != nil,
                  (try? WorkspaceRootValidator.validatedDirectory(directory)) != nil else { return }
            var info = stat()
            guard lstat(file.path, &info) == 0, info.st_mode & S_IFMT == S_IFREG else { return }
            _ = Darwin.unlink(file.path)
            _ = Darwin.rmdir(directory.path)
        }
    }

    /// A pasteboard-supplied name becomes one plain path component.
    static func importFileName(_ name: String) -> String {
        let cleaned = String(name.unicodeScalars.filter {
            !CharacterSet.controlCharacters.contains($0) && $0 != "/" && $0 != ":"
        }.map(Character.init)).trimmingCharacters(in: .whitespaces)
        let bounded = String(cleaned.suffix(120))
        return bounded.isEmpty || bounded.hasPrefix(".") ? "attachment" + bounded : bounded
    }

    private func ownedDirectory(_ binding: AgentAttachmentSnapshot.FileBinding) -> URL? {
        guard binding.originalPath != nil else { return nil }
        let directory = binding.url.deletingLastPathComponent()
        guard directory.deletingLastPathComponent().standardizedFileURL.path == rootURL.path,
              UUID(uuidString: directory.lastPathComponent) != nil else { return nil }
        return directory
    }

    /// The SHA-256 a private copy is stored under; nil when `binding` is not one.
    func contentHash(ofOwnedCopy binding: AgentAttachmentSnapshot.FileBinding) -> String? {
        guard ownedDirectory(binding) != nil else { return nil }
        let name = binding.url.deletingPathExtension().lastPathComponent
        return ChatImageStore.isContentHash(name) ? name : nil
    }

    /// Hands a private copy over to the chat that keeps its image. With a
    /// destination the file is renamed and no bytes are read; without one the
    /// chat already holds these bytes. The owner folder goes with its last file.
    func release(ownedCopy binding: AgentAttachmentSnapshot.FileBinding, to destination: URL?) throws {
        try lock.withLock {
            guard let directory = ownedDirectory(binding) else { throw CocoaError(.fileNoSuchFile) }
            _ = try WorkspaceRootValidator.validatedDirectory(directory)
            if let destination {
                guard Darwin.rename(binding.path, destination.path) == 0 else {
                    throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                }
            } else if Darwin.unlink(binding.path) != 0, errno != ENOENT {
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            _ = Darwin.rmdir(directory.path)
        }
    }

    func touch(bindings: [AgentAttachmentSnapshot.FileBinding]) {
        lock.withLock {
            guard (try? WorkspaceRootValidator.validatedDirectory(rootURL)) != nil else { return }
            for directory in Set(bindings.compactMap(ownedDirectory)) {
                guard (try? WorkspaceRootValidator.validatedDirectory(directory)) != nil else { continue }
                try? FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: directory.path)
            }
        }
    }

    func remove(bindings: [AgentAttachmentSnapshot.FileBinding]) throws {
        try lock.withLock {
            for directory in Set(bindings.compactMap(ownedDirectory)) { try removeDirectory(directory) }
        }
    }

    func remove(owner: UUID) throws {
        try lock.withLock { try removeDirectory(rootURL.appendingPathComponent(owner.uuidString.lowercased())) }
    }

    private func removeDirectory(_ directory: URL) throws {
        guard FileManager.default.fileExists(atPath: directory.path) else { return }
        // A forged snapshot can never cause deletion outside this store.
        _ = try WorkspaceRootValidator.validatedDirectory(rootURL)
        _ = try WorkspaceRootValidator.validatedDirectory(directory)
        try FileManager.default.removeItem(at: directory)
    }

    func pruneExpired(now: Date = .now) {
        lock.withLock { try? pruneLocked(now: now) }
    }

    private func pruneLocked(now: Date) throws {
        guard FileManager.default.fileExists(atPath: rootURL.path) else { return }
        _ = try WorkspaceRootValidator.validatedDirectory(rootURL)
        for directory in try FileManager.default.contentsOfDirectory(at: rootURL, includingPropertiesForKeys: [.contentModificationDateKey]) {
            guard UUID(uuidString: directory.lastPathComponent) != nil,
                  let modified = try directory.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate,
                  now.timeIntervalSince(modified) >= Self.retentionSeconds else { continue }
            try removeDirectory(directory)
        }
    }

    private func storedBytes() throws -> Int64 {
        var total: Int64 = 0
        for directory in try FileManager.default.contentsOfDirectory(at: rootURL, includingPropertiesForKeys: nil) {
            _ = try WorkspaceRootValidator.validatedDirectory(directory)
            for file in try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) {
                total += try BoundedFileReader.identity(at: file).size
                if total >= Self.maximumStoreBytes { return Self.maximumStoreBytes }
            }
        }
        return total
    }
}
