import Foundation

/// Content-free, explicitly enabled diagnostics. The serial queue owns file IO;
/// the lock fences queued events immediately when the owner disables logging.
final class LocalLifecycleJournal: @unchecked Sendable {
    static let preferenceKey = "localLifecycleJournalEnabled"
    static let maximumBytes = 1_024 * 1_024
    static let retentionSeconds: TimeInterval = 7 * 24 * 60 * 60
    static var defaultDirectory: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent(LocalChatStore.directoryName, isDirectory: true)
            .appendingPathComponent("LifecycleJournal", isDirectory: true)
    }
    static let shared: LocalLifecycleJournal = {
        let available = !AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment)
        let journal = LocalLifecycleJournal(directory: defaultDirectory,
                                            available: available)
        if available { journal.setEnabled(UserDefaults.standard.bool(forKey: preferenceKey)) }
        return journal
    }()

    enum Event: String, Codable, Sendable {
        case enabled, appLaunched, modelLoadStarted, modelLoadSucceeded, modelLoadFailed
        case modelUnloadRequested, permissionDenied, shutdownRequested, shutdownDeferred, shutdownCompleted
        case chatStoreErasure
    }
    struct Entry: Codable, Equatable, Sendable {
        let version: Int
        let timestamp: Date
        let event: Event
        var erasure: ChatStoreErasure.Detail? = nil
    }
    private enum Failure: Error { case unsafeFile, oversized }
    let directory: URL
    var fileURL: URL { directory.appendingPathComponent("events.jsonl") }
    private let queue: DispatchQueue
    private let lock = NSLock()
    private let available: Bool
    private let byteLimit: Int
    private let now: @Sendable () -> Date
    private var enabled = false
    private var epoch: UInt64 = 0
    private var writeFailed = false
    var hasWriteFailure: Bool { lock.withLock { writeFailed } }

    init(directory: URL, available: Bool = true, byteLimit: Int = maximumBytes,
         queue: DispatchQueue = DispatchQueue(label: "io.github.abgitdev.llmmini.lifecycle-journal", qos: .utility),
         now: @escaping @Sendable () -> Date = { Date() }) {
        self.directory = directory
        self.queue = queue
        self.available = available
        self.byteLimit = min(Self.maximumBytes, max(256, byteLimit))
        self.now = now
    }

    func setEnabled(_ value: Bool) {
        guard available else { return }
        lock.withLock { enabled = value; epoch &+= 1 }
        if value { record(.enabled) }
        else {
            queue.async { [self] in
                // Disabling is an erase request even if the owner enables
                // logging again before this queued operation starts. The new
                // epoch's events follow this erase on the same serial queue.
                // Remove only our fixed journal file, never a parent directory
                // or unrelated contents supplied by the owner.
                do {
                    if FileManager.default.fileExists(atPath: fileURL.path) {
                        try requireSafeDirectory()
                        try FileManager.default.removeItem(at: fileURL)
                    }
                    lock.withLock { writeFailed = false }
                } catch { lock.withLock { writeFailed = true } }
            }
        }
    }

    func record(_ event: Event) {
        record(event, erasure: nil)
    }

    func recordErasure(_ detail: ChatStoreErasure.Detail) {
        record(.chatStoreErasure, erasure: detail)
    }

    private func record(_ event: Event, erasure: ChatStoreErasure.Detail?) {
        guard available else { return }
        let revision = lock.withLock { enabled ? epoch : nil }
        guard let revision else { return }
        let timestamp = now()
        queue.async { [self] in
            guard lock.withLock({ enabled && epoch == revision }) else { return }
            do {
                try append(.init(version: 1, timestamp: timestamp, event: event, erasure: erasure))
                lock.withLock { writeFailed = false }
            } catch { lock.withLock { writeFailed = true } }
        }
    }

    private final class FlushReply: @unchecked Sendable {
        private let lock = NSLock()
        private var continuation: CheckedContinuation<Void, Never>?
        init(_ continuation: CheckedContinuation<Void, Never>) { self.continuation = continuation }
        func complete() {
            let pending = lock.withLock { let value = continuation; continuation = nil; return value }
            pending?.resume()
        }
    }

    func flush(timeout: TimeInterval? = nil) async {
        await withCheckedContinuation { continuation in
            let reply = FlushReply(continuation)
            queue.async { reply.complete() }
            // Diagnostics must never keep application shutdown waiting on IO.
            if let timeout {
                DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + max(0, timeout)) {
                    reply.complete()
                }
            }
        }
    }

    private func requireSafeDirectory() throws {
        let values = try directory.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
        guard values.isDirectory == true, values.isSymbolicLink != true else { throw Failure.unsafeFile }
    }

    private func append(_ entry: Entry) throws {
        let manager = FileManager.default
        if !manager.fileExists(atPath: directory.path) {
            try manager.createDirectory(at: directory, withIntermediateDirectories: true,
                                        attributes: [.posixPermissions: 0o700])
        }
        try requireSafeDirectory()
        try manager.setAttributes([.posixPermissions: 0o700], ofItemAtPath: directory.path)
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        var entries: [Entry] = []
        if manager.fileExists(atPath: fileURL.path) {
            let values = try fileURL.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
            guard values.isRegularFile == true, values.isSymbolicLink != true else { throw Failure.unsafeFile }
            let snapshot = try BoundedFileReader.read(at: fileURL, maximumBytes: Self.maximumBytes)
            guard !snapshot.isTruncated else { throw Failure.oversized }
            let cutoff = entry.timestamp.addingTimeInterval(-Self.retentionSeconds)
            entries = snapshot.data.split(separator: 10).compactMap { try? decoder.decode(Entry.self, from: Data($0)) }
                .filter { $0.version == 1 && $0.timestamp >= cutoff && $0.timestamp <= entry.timestamp }
        }
        entries.append(entry)
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.sortedKeys]
        var lines = try entries.map { try encoder.encode($0) + Data([10]) }
        var bytes = lines.reduce(0) { $0 + $1.count }
        while bytes > byteLimit, !lines.isEmpty { bytes -= lines.removeFirst().count }
        let data = lines.reduce(into: Data()) { $0.append($1) }
        try data.write(to: fileURL, options: .atomic)
        try manager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: fileURL.path)
    }
}
