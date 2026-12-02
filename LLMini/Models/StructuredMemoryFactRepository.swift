import Foundation
import SwiftData

/// One ChatStore owns this repository and its exclusively used fact context.
/// No context/model or database path crosses the immutable access boundary.
@MainActor
final class StructuredMemoryFactRepository: StructuredMemoryFactRepositoryContract {
    let repositoryID = UUID()
    private let context: ModelContext
    private let session: ChatPersistenceSession
    private let validateAccess: @MainActor (MemoryFactAccess) throws -> Void
    private var sessionFacts: [UUID: MemoryFactSnapshot] = [:]

    init(context: ModelContext, persistence: ChatPersistenceCoordinator,
         validateAccess: @escaping @MainActor (MemoryFactAccess) throws -> Void) throws {
        guard !context.autosaveEnabled else { throw MemoryFactError.contextNotClean }
        self.context = context
        self.session = try persistence.session(for: context, operation: "register structured memory owner")
        self.validateAccess = validateAccess
        try session.requireCleanFactContext()
    }

    func list(_ access: MemoryFactAccess) throws -> [MemoryFactSnapshot] {
        try validate(access)
        return try allFacts(access.storage).filter { $0.scope == access.scope }.sorted(by: Self.ordered)
    }

    func remember(_ text: String, access: MemoryFactAccess, origin: MemoryFactOrigin) throws -> MemoryFactMutation {
        try validate(access)
        let text = try MemoryFactPolicy.normalized(text)
        if let threadID = origin.savingChat, threadID != access.chat.threadID {
            throw MemoryFactError.foreignAccess
        }
        let all = try allFacts(access.storage)
        if let existing = all.first(where: { $0.scope == access.scope && $0.text == text }) {
            return .init(fact: existing, didChange: false)
        }
        let now = Date()
        let fact = MemoryFactSnapshot(id: UUID(), revision: UUID(), storage: access.storage,
            scope: access.scope, text: text, createdAt: now, updatedAt: now, origin: origin)
        guard !all.contains(where: { $0.id == fact.id }) else { throw MemoryFactError.corruptRecord }
        try MemoryFactPolicy.validateCollection(all + [fact])
        if access.storage == .session {
            sessionFacts[fact.id] = fact
        } else {
            let record = try Self.record(fact)
            try session.cleanFactTransaction(operation: "save structured memory create") {
                try session.insert(record)
            }
        }
        return .init(fact: fact, didChange: true)
    }

    func update(id: UUID, expectedRevision: UUID, text: String, access: MemoryFactAccess) throws -> MemoryFactMutation {
        try validate(access)
        let all = try allFacts(access.storage)
        let previous = try exact(id, revision: expectedRevision, access: access, all: all)
        let text = try MemoryFactPolicy.normalized(text)
        if let duplicate = all.first(where: { $0.id != id && $0.scope == access.scope && $0.text == text }) {
            throw MemoryFactError.duplicateOf(duplicate.id)
        }
        guard text != previous.text else { return .init(fact: previous, didChange: false) }
        let changed = MemoryFactSnapshot(id: id, revision: UUID(), storage: previous.storage,
            scope: previous.scope, text: text, createdAt: previous.createdAt,
            updatedAt: max(Date(), previous.updatedAt), origin: previous.origin)
        try MemoryFactPolicy.validateCollection(all.filter { $0.id != id } + [changed])
        if access.storage == .session {
            sessionFacts[id] = changed
        } else {
            let record = try localRecord(id)
            // No actor suspension exists between exact snapshot validation and
            // this transaction; the repository has one registered writer.
            try session.cleanFactTransaction(operation: "save structured memory update") {
                try session.update(record) {
                    $0.text = changed.text; $0.revision = changed.revision; $0.updatedAt = changed.updatedAt
                }
            }
        }
        return .init(fact: changed, didChange: true)
    }

    func delete(id: UUID, expectedRevision: UUID, access: MemoryFactAccess) throws {
        try validate(access)
        _ = try exact(id, revision: expectedRevision, access: access, all: allFacts(access.storage))
        if access.storage == .session {
            sessionFacts.removeValue(forKey: id)
        } else {
            let record = try localRecord(id)
            try session.cleanFactTransaction(operation: "save structured memory delete") {
                try session.delete(record)
            }
        }
    }

    func clearSession() { sessionFacts.removeAll(keepingCapacity: false) }

    func count(savedBy threadIDs: Set<UUID>) throws -> Int {
        try (allFacts(.local) + allFacts(.session)).filter {
            Self.belongsToDeletedChat($0.origin, threadIDs: threadIDs)
        }.count
    }

    /// One policy for deletion confirmations, individual chats and Erase All.
    private static func belongsToDeletedChat(_ origin: MemoryFactOrigin, threadIDs: Set<UUID>) -> Bool {
        if let threadID = origin.savingChat { return threadIDs.contains(threadID) }
        return false
    }

    func deleteSavedByChats(_ threadIDs: Set<UUID>) throws {
        try erase { Self.belongsToDeletedChat($0, threadIDs: threadIDs) }
    }

    func deleteOrphanedChatFacts(retaining threadIDs: Set<UUID>) throws {
        try erase { origin in
            if let threadID = origin.savingChat { return !threadIDs.contains(threadID) }
            return false
        }
    }

    func eraseAll(includingManual: Bool) throws {
        if includingManual {
            try session.requireCleanFactContext()
            let records = try context.fetch(FetchDescriptor<StoredMemoryFact>()).filter { !$0.isDeleted }
            try session.cleanFactTransaction(operation: "erase all memory facts") {
                for record in records { try session.delete(record) }
            }
            clearSession()
            return
        }
        try erase { origin in
            if case .manual = origin { return false }
            return true
        }
    }

    private func erase(where shouldDelete: (MemoryFactOrigin) -> Bool) throws {
        try session.requireCleanFactContext()
        let records = try context.fetch(FetchDescriptor<StoredMemoryFact>()).filter { !$0.isDeleted }
        let selected = try records.filter { try shouldDelete(Self.snapshot($0).origin) }
        if !selected.isEmpty {
            try session.cleanFactTransaction(operation: "erase chat memory facts") {
                for record in selected { try session.delete(record) }
            }
        }
        sessionFacts = sessionFacts.filter { !shouldDelete($0.value.origin) }
    }

    private func validate(_ access: MemoryFactAccess) throws {
        guard access.repositoryID == repositoryID else { throw MemoryFactError.foreignAccess }
        try MemoryFactPolicy.validateScope(access.scope)
        try validateAccess(access)
        try session.requireCleanFactContext()
    }

    private func allFacts(_ storage: MemoryFactStorage) throws -> [MemoryFactSnapshot] {
        let facts: [MemoryFactSnapshot]
        if storage == .session {
            facts = Array(sessionFacts.values)
        } else {
            var query = FetchDescriptor<StoredMemoryFact>()
            query.fetchLimit = MemoryFactPolicy.maximumFacts + 1
            facts = try context.fetch(query).filter { !$0.isDeleted }.map(Self.snapshot)
        }
        try MemoryFactPolicy.validateCollection(facts)
        return facts
    }

    private func exact(_ id: UUID, revision: UUID, access: MemoryFactAccess,
                       all: [MemoryFactSnapshot]) throws -> MemoryFactSnapshot {
        guard let fact = all.first(where: { $0.id == id && $0.scope == access.scope }) else {
            throw MemoryFactError.missing
        }
        guard fact.revision == revision else { throw MemoryFactError.staleRevision }
        return fact
    }

    private func localRecord(_ id: UUID) throws -> StoredMemoryFact {
        var query = FetchDescriptor<StoredMemoryFact>(predicate: #Predicate { $0.id == id })
        query.fetchLimit = 2
        let matches = try context.fetch(query).filter { !$0.isDeleted }
        guard matches.count <= 1 else { throw MemoryFactError.corruptRecord }
        guard let record = matches.first else { throw MemoryFactError.missing }
        return record
    }

    private static func ordered(_ first: MemoryFactSnapshot, _ second: MemoryFactSnapshot) -> Bool {
        first.createdAt == second.createdAt ? first.id.uuidString < second.id.uuidString : first.createdAt < second.createdAt
    }

    private static func record(_ fact: MemoryFactSnapshot) throws -> StoredMemoryFact {
        let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
        let scope = try encoder.encode(fact.scope), origin = try encoder.encode(fact.origin)
        guard scope.count <= MemoryFactPolicy.maximumMetadataBytes && origin.count <= MemoryFactPolicy.maximumMetadataBytes else {
            throw MemoryFactError.corruptRecord
        }
        return StoredMemoryFact(id: fact.id, revision: fact.revision, text: fact.text,
            createdAt: fact.createdAt, updatedAt: fact.updatedAt, scopeData: scope, originData: origin)
    }

    private static func snapshot(_ record: StoredMemoryFact) throws -> MemoryFactSnapshot {
        guard record.scopeData.count <= MemoryFactPolicy.maximumMetadataBytes,
              record.originData.count <= MemoryFactPolicy.maximumMetadataBytes else { throw MemoryFactError.corruptRecord }
        do {
            let decoder = JSONDecoder()
            return MemoryFactSnapshot(id: record.id, revision: record.revision, storage: .local,
                scope: try decoder.decode(MemoryFactScope.self, from: record.scopeData), text: record.text,
                createdAt: record.createdAt, updatedAt: record.updatedAt,
                origin: try decoder.decode(MemoryFactOrigin.self, from: record.originData))
        } catch { throw MemoryFactError.corruptRecord }
    }
}

enum MemoryFactPolicy {
    static let maximumFacts = 512
    static let maximumFactBytes = 2_048
    static let maximumTotalBytes = 512 * 1024
    static let maximumMetadataBytes = 8 * 1024

    static func normalized(_ text: String) throws -> String {
        // Bound input before normalization too; no unbounded cleaner allocation.
        guard text.utf8.count <= maximumFactBytes && !text.contains("\0") else { throw MemoryFactError.invalidText }
        let value = text.precomposedStringWithCanonicalMapping.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !value.isEmpty && value.utf8.count <= maximumFactBytes else { throw MemoryFactError.invalidText }
        return value
    }

    static func validateScope(_ scope: MemoryFactScope) throws {
        if case .workspace(let root) = scope {
            let path = root.path
            guard path.hasPrefix("/"), path.utf8.count <= AgentToolbox.maxPathBytes, !path.contains("\0"),
                  URL(fileURLWithPath: path).standardizedFileURL.path == path,
                  root.inode > 0, (0..<1_000_000_000).contains(root.birthNanoseconds) else {
                throw MemoryFactError.corruptRecord
            }
        }
    }

    static func validateCollection(_ facts: [MemoryFactSnapshot]) throws {
        guard facts.count <= maximumFacts else { throw MemoryFactError.capacityExceeded }
        guard Set(facts.map(\.id)).count == facts.count else { throw MemoryFactError.corruptRecord }
        var total = 0
        var uniqueText: [MemoryFactScope: Set<String>] = [:]
        for fact in facts {
            guard (try? normalized(fact.text)) == fact.text,
                  fact.createdAt.timeIntervalSinceReferenceDate.isFinite,
                  fact.updatedAt.timeIntervalSinceReferenceDate.isFinite,
                  fact.createdAt <= fact.updatedAt else { throw MemoryFactError.corruptRecord }
            try validateScope(fact.scope)
            guard uniqueText[fact.scope, default: []].insert(fact.text).inserted else { throw MemoryFactError.corruptRecord }
            total += fact.text.utf8.count
            guard total <= maximumTotalBytes else { throw MemoryFactError.capacityExceeded }
        }
    }
}
