import Foundation
import SQLite3
import Darwin

struct KnowledgeStoredState: Codable, Equatable, Sendable {
    let threadID: UUID
    var binding: KnowledgeBinding?
    var generation: KnowledgeGeneration?
    var receipts: [KnowledgeRetrievalReceipt] = []
    var encoderSelection: KnowledgeEncoderSelection?
    var selectedBackend: KnowledgeRetrievalBackend? = nil
    var backend: KnowledgeRetrievalBackend {
        selectedBackend ?? generation?.retrievalBackend ?? (encoderSelection == nil ? .lexical : .e5)
    }
    func validate(storage: KnowledgeStorage) throws {
        guard receipts.count <= 32, binding == nil || (binding?.threadID == threadID && binding?.storage == storage && (binding?.bookmark.count ?? 0) <= 65_536) else { throw KnowledgeError.corrupt }
        if let generation { guard let binding else { throw KnowledgeError.corrupt }; try KnowledgeIndexValidation.generation(generation, binding: binding) }
        if let encoderSelection {
            guard !encoderSelection.bookmark.isEmpty, encoderSelection.bookmark.count <= 65_536,
                  KnowledgeHash.isDigest(encoderSelection.package.fingerprint),
                  KnowledgeHash.isDigest(encoderSelection.package.profile.fingerprint) else { throw KnowledgeError.corrupt }
        }
        for receipt in receipts { guard receipt.threadID == threadID else { throw KnowledgeError.corrupt }; try KnowledgeIndexValidation.receipt(receipt) }
    }
}

/// One dedicated synchronous writer on the persistence owner actor. No shared
/// chat context/SQLite connection, awaits inside transactions or live-file unlink.
/// Local root is injected by App/ChatStore and must already be owned/private;
/// the selected knowledge source root is never a persistence destination.
@MainActor
final class KnowledgeIndexDatabase {
    let storage: KnowledgeStorage
    private(set) var ownedRoot: KnowledgeRoot?
    private var connection: OpaquePointer?
    private var temporary: [UUID: KnowledgeStoredState] = [:]
    private var serializedSizes: [UUID: Int] = [:]
    private(set) var retainedEncodedBytes = 0
    var retainedChatCount: Int { serializedSizes.count }
    private var closed = false
    private let beforeCommit: () throws -> Void
    init(storage: KnowledgeStorage, ownedDirectory: URL? = nil, beforeCommit: @escaping () throws -> Void = {}) throws {
        self.storage = storage; self.beforeCommit = beforeCommit
        if storage == .temporary { guard ownedDirectory == nil else { throw KnowledgeError.storage }; return }
        guard let ownedDirectory else { throw KnowledgeError.storage }
        let root = try WorkspaceRootValidator.validatedDirectory(ownedDirectory)
        try WorkspaceRootValidator.withValidatedDirectoryDescriptor(root.url) { _, fd in
            var info = stat(); guard fstat(fd, &info) == 0, info.st_uid == getuid(), info.st_mode & 0o777 == 0o700 else { throw KnowledgeError.storage }
        }
        ownedRoot = KnowledgeRoot(selected: root)
        let url = root.url.appendingPathComponent("Knowledge.sqlite")
        let status = sqlite3_open_v2(url.path, &connection, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX | SQLITE_OPEN_NOFOLLOW, nil)
        guard status == SQLITE_OK else { if let connection { sqlite3_close(connection) }; connection = nil; throw KnowledgeError.storage }
        do {
            guard chmod(url.path, 0o600) == 0 else { throw KnowledgeError.storage }
            try sql("PRAGMA trusted_schema=OFF")
            try sql("PRAGMA journal_mode=DELETE")
            try sql("PRAGMA synchronous=FULL")
            try sql("PRAGMA secure_delete=ON")
            try sql("PRAGMA page_size=4096")
            try sql("PRAGMA max_page_count=65536")
            sqlite3_busy_timeout(connection, 1_000)
            sqlite3_limit(connection, SQLITE_LIMIT_LENGTH, Int32(KnowledgeLimits.maximumSnapshotBytes + 1024))
            try sql("CREATE TABLE IF NOT EXISTS knowledge_v1(thread_id TEXT PRIMARY KEY NOT NULL, state BLOB NOT NULL)")
            try readExistingSizeInventory()
        } catch { if let connection { sqlite3_close(connection) }; connection = nil; throw error }
    }
    func read(_ threadID: UUID) throws -> KnowledgeStoredState {
        guard !closed else { throw KnowledgeError.storage }
        if storage == .temporary { return temporary[threadID] ?? .init(threadID: threadID) }
        let statement = try prepare("SELECT state FROM knowledge_v1 WHERE thread_id=?1"); defer { sqlite3_finalize(statement) }
        try bind(threadID.uuidString, statement, 1)
        let step = sqlite3_step(statement)
        if step == SQLITE_DONE {
            guard serializedSizes[threadID] == nil else { throw KnowledgeError.corrupt }
            return .init(threadID: threadID)
        }
        guard step == SQLITE_ROW, sqlite3_column_type(statement, 0) == SQLITE_BLOB else { throw KnowledgeError.storage }
        let count = Int(sqlite3_column_bytes(statement, 0))
        guard count > 0, count <= KnowledgeStorageQuota.maximumStateBytes, serializedSizes[threadID] == count, let bytes = sqlite3_column_blob(statement, 0) else { throw KnowledgeError.corrupt }
        let value = try JSONDecoder().decode(KnowledgeStoredState.self, from: Data(bytes: bytes, count: count))
        guard value.threadID == threadID, sqlite3_step(statement) == SQLITE_DONE else { throw KnowledgeError.corrupt }
        try value.validate(storage: storage); return value
    }
    func save(_ value: KnowledgeStoredState) throws {
        guard !closed else { throw KnowledgeError.storage }
        try value.validate(storage: storage)
        // Temporary and Local both pay the same complete encoded-state check.
        // The old value remains live until every quota and commit succeeds.
        let data = try KnowledgeHash.encode(value)
        let nextBytes = try KnowledgeStorageQuota.projectedBytes(storage: storage,
            currentBytes: retainedEncodedBytes, currentChats: serializedSizes.count,
            previousSize: serializedSizes[value.threadID], incomingSize: data.count)
        if storage == .temporary {
            try beforeCommit()
            temporary[value.threadID] = value
            serializedSizes[value.threadID] = data.count; retainedEncodedBytes = nextBytes
            return
        }
        try sql("BEGIN IMMEDIATE")
        do {
            let statement = try prepare("INSERT INTO knowledge_v1(thread_id,state) VALUES(?1,?2) ON CONFLICT(thread_id) DO UPDATE SET state=excluded.state")
            defer { sqlite3_finalize(statement) }
            try bind(value.threadID.uuidString, statement, 1)
            let result = data.withUnsafeBytes { sqlite3_bind_blob(statement, 2, $0.baseAddress, Int32($0.count), unsafeBitCast(-1, to: sqlite3_destructor_type.self)) }
            guard result == SQLITE_OK, sqlite3_step(statement) == SQLITE_DONE else { throw KnowledgeError.storage }
            try beforeCommit(); try sql("COMMIT")
            serializedSizes[value.threadID] = data.count; retainedEncodedBytes = nextBytes
        } catch { try? sql("ROLLBACK"); throw error }
    }
    func closeAfterJoin() throws {
        guard !closed else { return }
        if let connection { guard sqlite3_close(connection) == SQLITE_OK else { throw KnowledgeError.busy }; self.connection = nil }
        temporary.removeAll(); serializedSizes.removeAll(); retainedEncodedBytes = 0; closed = true
    }
    func delete(_ threadID: UUID) throws {
        guard !closed else { throw KnowledgeError.storage }
        guard let oldSize = serializedSizes[threadID] else { return }
        if storage == .temporary {
            try beforeCommit()
            temporary[threadID] = nil; serializedSizes[threadID] = nil
            retainedEncodedBytes -= oldSize; return
        }
        try sql("BEGIN IMMEDIATE")
        do {
            let statement = try prepare("DELETE FROM knowledge_v1 WHERE thread_id=?1")
            defer { sqlite3_finalize(statement) }
            try bind(threadID.uuidString, statement, 1)
            guard sqlite3_step(statement) == SQLITE_DONE, sqlite3_changes(connection) == 1 else { throw KnowledgeError.storage }
            try beforeCommit(); try sql("COMMIT")
            serializedSizes[threadID] = nil; retainedEncodedBytes -= oldSize
        } catch { try? sql("ROLLBACK"); throw error }
    }
    func eraseAll() throws {
        guard !closed else { throw KnowledgeError.storage }
        if storage == .local {
            try sql("BEGIN IMMEDIATE")
            do {
                try sql("DELETE FROM knowledge_v1")
                try beforeCommit(); try sql("COMMIT")
            } catch { try? sql("ROLLBACK"); throw error }
        } else { try beforeCommit() }
        temporary.removeAll(); serializedSizes.removeAll(); retainedEncodedBytes = 0
        if storage == .local {
            try sql("PRAGMA temp_store=MEMORY")
            try sql("VACUUM")
        }
    }
    private func readExistingSizeInventory() throws {
        let statement = try prepare("SELECT thread_id,length(state) FROM knowledge_v1")
        defer { sqlite3_finalize(statement) }
        while true {
            let step = sqlite3_step(statement)
            if step == SQLITE_DONE { return }
            guard step == SQLITE_ROW, let text = sqlite3_column_text(statement, 0),
                  let id = UUID(uuidString: String(cString: text)), serializedSizes[id] == nil else { throw KnowledgeError.corrupt }
            let bytes = Int(sqlite3_column_int64(statement, 1))
            guard bytes > 0, bytes <= KnowledgeStorageQuota.maximumStateBytes,
                  serializedSizes.count < KnowledgeStorageQuota.maximumChats,
                  bytes <= KnowledgeStorageQuota.maximumLocalBytes - retainedEncodedBytes else { throw KnowledgeError.bounds }
            serializedSizes[id] = bytes; retainedEncodedBytes += bytes
        }
    }
    private func prepare(_ text: String) throws -> OpaquePointer {
        guard let connection else { throw KnowledgeError.storage }
        var statement: OpaquePointer?
        guard sqlite3_prepare_v2(connection, text, -1, &statement, nil) == SQLITE_OK, let statement else {
            if let statement { sqlite3_finalize(statement) }; throw KnowledgeError.storage
        }
        return statement
    }
    private func bind(_ text: String, _ statement: OpaquePointer, _ index: Int32) throws {
        guard sqlite3_bind_text(statement, index, text, -1, unsafeBitCast(-1, to: sqlite3_destructor_type.self)) == SQLITE_OK else { throw KnowledgeError.storage }
    }
    private func sql(_ text: String) throws { guard let connection, sqlite3_exec(connection, text, nil, nil, nil) == SQLITE_OK else { throw KnowledgeError.storage } }
}
