import Foundation
import SQLite3
import Darwin

/// Removes the bytes of deleted chats from the local SwiftData store.
///
/// A SwiftData delete only unlinks rows. Apple's SQLite defaults to
/// `secure_delete=FAST`, so the text stays in freed pages of `Chats.store` and
/// in older WAL frames until SQLite happens to reuse them. A private connection
/// rebuilds the file with VACUUM (in memory, so no copy lands in a temporary
/// file) and truncates the WAL to zero bytes. Callers must retain a pending
/// marker until every step succeeds; an open container can prevent a checkpoint.
enum ChatStoreErasure {
    enum Outcome: Equatable, Sendable, Codable {
        case erased
        /// Nothing on disk to erase: no store file, or an in-memory store.
        case notNeeded
        /// Another connection was using the store; the next launch erases.
        case busy
        case failed(Int32)
    }

    enum Step: String, Codable, Sendable {
        case open, trustedSchema, secureDelete, tempStore, checkpointBefore
        case vacuum, checkpointAfter, history, marker, helper, complete
    }

    struct Checkpoint: Equatable, Codable, Sendable {
        var prepare: Int32
        var step: Int32?
        var busy: Int32?
        var log: Int32?
        var checkpointed: Int32?
    }

    /// Only fixed step names and numbers cross the diagnostic boundary.
    /// sqlite3_errmsg can include SQL identifiers or paths, so classify known
    /// messages instead of persisting arbitrary SQLite text.
    struct Detail: Equatable, Codable, Sendable {
        var step: Step = .complete
        var open: Int32?
        var trustedSchema: Int32?
        var secureDelete: Int32?
        var tempStore: Int32?
        var before: Checkpoint?
        var vacuum: Int32?
        var vacuumExtended: Int32?
        // 0: no error, 1: statements in progress, 2: within transaction,
        // 3: locked, 4: busy, 5: interrupted, 6: other sqlite3_errmsg.
        var vacuumMessage: Int32?
        var after: Checkpoint?
        var code: Int32 = 0

        var shortCode: String { "\(step.rawValue)-\(code)" }
    }

    struct Report: Equatable, Codable, Sendable {
        var outcome: Outcome
        var detail: Detail
    }

    struct Dependencies: Sendable {
        var attempt: @Sendable (URL, Int32) -> Report
        var child: @Sendable (URL) -> Report
        var retryDelays: [Duration]

        init(attempt: @escaping @Sendable (URL, Int32) -> Report = { diagnose(at: $0, busyTimeoutMilliseconds: $1) },
             child: @escaping @Sendable (URL) -> Report = { runHelper(at: $0) },
             retryDelays: [Duration] = Array(repeating: .milliseconds(400), count: 10)) {
            self.attempt = attempt; self.child = child; self.retryDelays = retryDelays
        }
        static let live = Dependencies()
    }

    static func markerURL(for storeURL: URL) -> URL {
        URL(fileURLWithPath: storeURL.path + ".erase-pending")
    }

    static func hasPendingErasure(at storeURL: URL) -> Bool {
        var info = stat()
        return lstat(markerURL(for: storeURL).path, &info) == 0
    }

    /// Persist intent before deleting rows, including when the process exits
    /// between the commit and its first checkpoint. Never follow a marker link.
    static func markPending(at storeURL: URL) -> Int32 {
        let fd = open(markerURL(for: storeURL).path, O_WRONLY | O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0o600)
        guard fd >= 0 else { return errno }
        defer { close(fd) }
        var info = stat()
        guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG,
              info.st_uid == getuid(), info.st_nlink == 1 else { return EINVAL }
        guard fchmod(fd, 0o600) == 0, ftruncate(fd, 0) == 0, fsync(fd) == 0 else { return errno }
        return syncDirectory(for: storeURL)
    }

    static func removePending(at storeURL: URL) -> Int32 {
        guard unlink(markerURL(for: storeURL).path) == 0 || errno == ENOENT else { return errno }
        return syncDirectory(for: storeURL)
    }

    private static func syncDirectory(for storeURL: URL) -> Int32 {
        let fd = open(storeURL.deletingLastPathComponent().path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else { return errno }
        defer { close(fd) }
        return fsync(fd) == 0 ? 0 : errno
    }

    /// Only a file that already is a SQLite database, with an empty WAL or a
    /// well-formed WAL header, is ever opened here. Anything else stays exactly
    /// as found: a store SwiftData cannot open must not be rewritten first.
    static func isRecognizableStore(at storeURL: URL) -> Bool {
        guard prefix(of: storeURL, count: 16) == Data("SQLite format 3\u{0}".utf8) else { return false }
        var info = stat()
        guard lstat(storeURL.path + "-wal", &info) == 0 else { return true }
        guard info.st_mode & S_IFMT == S_IFREG else { return false }
        if info.st_size == 0 { return true }
        guard info.st_size >= 32, let header = prefix(of: URL(fileURLWithPath: storeURL.path + "-wal"), count: 4)
        else { return false }
        let magic = header.reduce(UInt32(0)) { $0 << 8 | UInt32($1) }
        return magic == 0x377f0682 || magic == 0x377f0683
    }

    private static func prefix(of url: URL, count: Int) -> Data? {
        let fd = open(url.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else { return nil }
        defer { close(fd) }
        var buffer = [UInt8](repeating: 0, count: count)
        guard read(fd, &buffer, count) == count else { return nil }
        return Data(buffer)
    }

    /// SQLite's NOFOLLOW refuses a symbolic link anywhere in the path, and
    /// Foundation reports a home under /private/tmp as /tmp. Resolve only the
    /// directories, so a relocated or linked folder still erases; the store
    /// file itself is still opened with NOFOLLOW and must not be a link.
    static func canonicalStoreURL(_ storeURL: URL) -> URL? {
        guard let resolved = realpath(storeURL.deletingLastPathComponent().path, nil) else { return nil }
        defer { free(resolved) }
        return URL(fileURLWithPath: String(cString: resolved), isDirectory: true)
            .appendingPathComponent(storeURL.lastPathComponent, isDirectory: false)
    }

    static func needsErasure(at storeURL: URL) -> Bool {
        if hasPendingErasure(at: storeURL) { return true }
        var info = stat()
        if lstat(storeURL.path + "-wal", &info) == 0, info.st_size > 0 { return true }
        guard lstat(storeURL.path, &info) == 0 else { return false }
        guard info.st_mode & S_IFMT == S_IFREG else { return true }
        var connection: OpaquePointer?
        defer { sqlite3_close_v2(connection) }
        guard let canonical = canonicalStoreURL(storeURL) else { return true }
        guard sqlite3_open_v2(canonical.path, &connection, SQLITE_OPEN_READONLY | SQLITE_OPEN_NOFOLLOW,
                              nil) == SQLITE_OK, let connection else { return true }
        var statement: OpaquePointer?
        defer { sqlite3_finalize(statement) }
        guard sqlite3_prepare_v2(connection, "PRAGMA freelist_count", -1, &statement, nil) == SQLITE_OK,
              sqlite3_step(statement) == SQLITE_ROW else { return true }
        return sqlite3_column_int(statement, 0) > 0
    }

    static let helperArgument = "--erase-chat-store"

    /// No directory creation, model services, preferences or SwiftUI in the
    /// helper. The command line cannot choose an arbitrary SQLite database.
    static func handleCommandLine(_ arguments: [String], expectedStoreURL: URL) -> Int32? {
        guard arguments.contains(helperArgument) else { return nil }
        guard arguments.count == 3, arguments[1] == helperArgument,
              validatedHelperStore(URL(fileURLWithPath: arguments[2]), expected: expectedStoreURL) else { return 64 }
        let report = diagnose(at: expectedStoreURL, busyTimeoutMilliseconds: 15_000)
        guard let data = try? JSONEncoder().encode(report) else { return 70 }
        FileHandle.standardOutput.write(data)
        return report.outcome == .erased ? 0 : 1
    }

    private static func validatedHelperStore(_ url: URL, expected: URL) -> Bool {
        guard let canonical = canonicalStoreURL(expected),
              canonicalStoreURL(url)?.path == canonical.path else { return false }
        let expected = canonical
        var directory = stat(), file = stat()
        return lstat(expected.deletingLastPathComponent().path, &directory) == 0
            && directory.st_mode & S_IFMT == S_IFDIR && directory.st_uid == getuid()
            && lstat(expected.path, &file) == 0 && file.st_mode & S_IFMT == S_IFREG
            && file.st_uid == getuid() && file.st_nlink == 1
    }

    static var expectedStoreURL: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent(LocalChatStore.directoryName, isDirectory: true)
            .appendingPathComponent("Chats.store")
    }

    private static func runHelper(at storeURL: URL) -> Report {
        let failure = Report(outcome: .failed(SQLITE_CANTOPEN), detail: .init(step: .helper, code: SQLITE_CANTOPEN))
        // XCTest must never relaunch its host or touch a default user store.
        let environment = ProcessInfo.processInfo.environment
        guard !AppLaunchPolicy.isIsolatedTestHost(environment: environment),
              validatedHelperStore(storeURL, expected: expectedStoreURL),
              let executable = Bundle.main.executableURL else { return failure }
        let process = Process(), output = Pipe()
        process.executableURL = executable
        process.arguments = [helperArgument, storeURL.path]
        process.standardInput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        process.standardOutput = output
        do { try process.run() } catch { return failure }
        let deadline = DispatchTime.now().uptimeNanoseconds + 17_000_000_000
        while process.isRunning && DispatchTime.now().uptimeNanoseconds < deadline {
            Thread.sleep(forTimeInterval: 0.01)
        }
        if process.isRunning { kill(process.processIdentifier, SIGKILL); process.waitUntilExit(); return failure }
        let data = output.fileHandleForReading.readDataToEndOfFile()
        guard data.count <= 8_192, let report = try? JSONDecoder().decode(Report.self, from: data),
              process.terminationReason == .exit,
              (report.outcome != .erased || process.terminationStatus == 0) else { return failure }
        return report
    }

    static func eraseFreedContent(at storeURL: URL, busyTimeoutMilliseconds: Int32 = 1_000) -> Outcome {
        diagnose(at: storeURL, busyTimeoutMilliseconds: busyTimeoutMilliseconds).outcome
    }

    static func diagnose(at storeURL: URL, busyTimeoutMilliseconds: Int32 = 1_000) -> Report {
        var detail = Detail()
        var info = stat()
        guard lstat(storeURL.path, &info) == 0 else {
            let missing = errno == ENOENT
            let hasWAL = lstat(storeURL.path + "-wal", &info) == 0 && info.st_size > 0
            return .init(outcome: missing && !hasWAL && !hasPendingErasure(at: storeURL) ? .notNeeded : .failed(SQLITE_CANTOPEN),
                         detail: .init(step: .open, code: SQLITE_CANTOPEN))
        }
        guard info.st_mode & S_IFMT == S_IFREG else {
            return .init(outcome: .failed(SQLITE_CANTOPEN),
                         detail: .init(step: .open, open: SQLITE_CANTOPEN, code: SQLITE_CANTOPEN))
        }
        guard isRecognizableStore(at: storeURL) else {
            return .init(outcome: .failed(SQLITE_NOTADB), detail: .init(step: .open, code: SQLITE_NOTADB))
        }
        guard let canonical = canonicalStoreURL(storeURL) else {
            return .init(outcome: .failed(SQLITE_CANTOPEN), detail: .init(step: .open, code: SQLITE_CANTOPEN))
        }
        var connection: OpaquePointer?
        defer { sqlite3_close_v2(connection) }
        // READWRITE without CREATE: never create a store that is not there.
        let opened = sqlite3_open_v2(canonical.path, &connection,
                                     SQLITE_OPEN_READWRITE | SQLITE_OPEN_NOFOLLOW | SQLITE_OPEN_FULLMUTEX, nil)
        detail.open = opened
        guard opened == SQLITE_OK, let database = connection else {
            return failed(opened, at: .open, detail: detail)
        }
        // The budget bounds waiting for other connections only. VACUUM itself is
        // never interrupted: a large store must still finish erasing.
        let deadline = Deadline(milliseconds: max(1, busyTimeoutMilliseconds))
        for (step, setting) in [(Step.trustedSchema, "PRAGMA trusted_schema=OFF"),
                                (.secureDelete, "PRAGMA secure_delete=ON"),
                                (.tempStore, "PRAGMA temp_store=MEMORY")] {
            sqlite3_busy_timeout(database, deadline.remainingMilliseconds)
            let status = sqlite3_exec(database, setting, nil, nil, nil)
            switch step {
            case .trustedSchema: detail.trustedSchema = status
            case .secureDelete: detail.secureDelete = status
            default: detail.tempStore = status
            }
            guard status == SQLITE_OK else { return failed(status, at: step, detail: detail) }
        }
        sqlite3_busy_timeout(database, deadline.remainingMilliseconds)
        let before = truncateWAL(database)
        detail.before = before.values
        guard before.status == SQLITE_OK else { return failed(before.status, at: .checkpointBefore, detail: detail) }
        sqlite3_busy_timeout(database, deadline.remainingMilliseconds)
        let vacuumed = sqlite3_exec(database, "VACUUM", nil, nil, nil)
        detail.vacuum = vacuumed
        detail.vacuumExtended = sqlite3_extended_errcode(database)
        detail.vacuumMessage = vacuumMessageCode(String(cString: sqlite3_errmsg(database)), status: vacuumed)
        guard vacuumed == SQLITE_OK else { return failed(vacuumed, at: .vacuum, detail: detail) }
        // VACUUM wrote the rebuilt pages to the WAL. Moving them into the main
        // file also cuts its old tail, and TRUNCATE leaves the WAL empty.
        sqlite3_busy_timeout(database, deadline.remainingMilliseconds)
        let after = truncateWAL(database)
        detail.after = after.values
        guard after.status == SQLITE_OK else { return failed(after.status, at: .checkpointAfter, detail: detail) }
        return .init(outcome: .erased, detail: detail)
    }

    private static func truncateWAL(_ database: OpaquePointer) -> (status: Int32, values: Checkpoint) {
        var statement: OpaquePointer?
        defer { sqlite3_finalize(statement) }
        let prepared = sqlite3_prepare_v2(database, "PRAGMA wal_checkpoint(TRUNCATE)", -1, &statement, nil)
        var values = Checkpoint(prepare: prepared)
        guard prepared == SQLITE_OK else { return (prepared, values) }
        let step = sqlite3_step(statement)
        values.step = step
        guard step == SQLITE_ROW else { return (step, values) }
        // Columns: busy, WAL frames, checkpointed frames. A store in rollback
        // journal mode reports -1 for both frame counts.
        values.busy = sqlite3_column_int(statement, 0)
        values.log = sqlite3_column_int(statement, 1)
        values.checkpointed = sqlite3_column_int(statement, 2)
        return (values.busy == 0 && values.log == values.checkpointed ? SQLITE_OK : SQLITE_BUSY, values)
    }

    private static func failed(_ status: Int32, at step: Step, detail: Detail) -> Report {
        var detail = detail
        detail.step = step; detail.code = status
        return .init(outcome: outcome(for: status), detail: detail)
    }

    private static func vacuumMessageCode(_ message: String, status: Int32) -> Int32 {
        if status == SQLITE_OK { return 0 }
        switch message {
        case "cannot VACUUM - SQL statements in progress": return 1
        case "cannot VACUUM from within a transaction": return 2
        case "database is locked", "database table is locked": return 3
        case "database is busy": return 4
        case "interrupted": return 5
        default: return 6
        }
    }

    private final class Deadline {
        let end: UInt64
        init(milliseconds: Int32) {
            end = DispatchTime.now().uptimeNanoseconds + UInt64(milliseconds) * 1_000_000
        }
        var remainingMilliseconds: Int32 {
            let now = DispatchTime.now().uptimeNanoseconds
            return now >= end ? 0 : Int32((end - now) / 1_000_000)
        }
    }

    private static func outcome(for status: Int32) -> Outcome {
        switch status & 0xFF {
        case SQLITE_BUSY, SQLITE_LOCKED: .busy
        default: .failed(status)
        }
    }
}
