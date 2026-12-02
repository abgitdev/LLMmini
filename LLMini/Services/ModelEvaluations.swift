import Foundation
import CoreFoundation

/// Reads the existing v1 envelopes. Failure rejects the whole selection so a
/// truncated or ambiguous dataset cannot look like a complete leaderboard.
enum ModelEvaluations {
    struct Identity: Hashable, Sendable {
        let model: String
        let packageFingerprint: String?
        let sourceRevision: String
        let sourceFingerprint: String
        let task: String
        var skillFingerprint: String? = nil
    }

    struct Record: Identifiable, Sendable {
        let id: String
        let identity: Identity
        let passed: Bool
        let durationSeconds: Double
        let toolCalls: Int
        let failedToolCalls: Int
        let failureReason: String?
        let evidence: [String]
        let file: URL
        var verdict: String? = nil
    }

    struct Row: Identifiable, Sendable {
        let id: Identity
        let records: [Record]
        var passed: Int { records.filter(\.passed).count }
        var meanSeconds: Double {
            // Divide first to avoid overflow when valid finite durations sum.
            records.reduce(0) { $0 + $1.durationSeconds / Double(records.count) }
        }
        var toolCalls: Int { records.reduce(0) { $0 + $1.toolCalls } }
        var failedToolCalls: Int { records.reduce(0) { $0 + $1.failedToolCalls } }
    }

    struct ReadError: Error, Sendable {
        enum Kind: Sendable { case invalidRecord, duplicateRun, limit, unreadable }
        let kind: Kind
        let file: URL
    }

    struct Limits: Sendable {
        var entries = 100_000
        var records = 2_000
        var recordBytes = 1_048_576
        var totalBytes = 64 * 1_048_576
    }

    static func read(directory: URL, limits: Limits = .init()) throws -> [Row] {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        guard (try? root.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else {
            throw ReadError(kind: .unreadable, file: directory)
        }
        var traversalError: URL?
        guard let walker = FileManager.default.enumerator(at: root,
            includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey],
            errorHandler: { url, _ in traversalError = url; return false }) else {
            throw ReadError(kind: .unreadable, file: root)
        }
        var paths: [URL] = []
        var count = 0
        for case let url as URL in walker {
            try Task.checkCancellation()
            count += 1
            guard count <= limits.entries else { throw ReadError(kind: .limit, file: root) }
            guard url.lastPathComponent.hasSuffix("-evaluation.json") else { continue }
            let values = try url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
            guard values.isRegularFile == true, values.isSymbolicLink != true,
                  contained(url, in: root) else { throw ReadError(kind: .unreadable, file: url) }
            paths.append(url)
            guard paths.count <= limits.records else { throw ReadError(kind: .limit, file: root) }
        }
        if let traversalError { throw ReadError(kind: .unreadable, file: traversalError) }
        var seen = Set<String>()
        var groups: [Identity: [Record]] = [:]
        var totalBytes = 0
        var totalCalls = 0
        for url in paths.sorted(by: { $0.path < $1.path }) {
            try Task.checkCancellation()
            guard contained(url, in: root) else { throw ReadError(kind: .unreadable, file: url) }
            let handle = try FileHandle(forReadingFrom: url)
            let data: Data
            do { defer { try? handle.close() }; data = try handle.read(upToCount: limits.recordBytes + 1) ?? Data() }
            totalBytes += data.count
            guard data.count <= limits.recordBytes, totalBytes <= limits.totalBytes else {
                throw ReadError(kind: .limit, file: url)
            }
            let record = try decode(data, file: url)
            guard seen.insert(record.id).inserted else { throw ReadError(kind: .duplicateRun, file: url) }
            let sum = totalCalls.addingReportingOverflow(record.toolCalls)
            guard !sum.overflow else { throw ReadError(kind: .limit, file: url) }
            totalCalls = sum.partialValue
            groups[record.identity, default: []].append(record)
        }
        return groups.map { Row(id: $0.key, records: $0.value) }.sorted {
            let a = $0.id, b = $1.id
            return [a.model, a.packageFingerprint ?? "None", a.sourceRevision, a.sourceFingerprint, a.task, a.skillFingerprint ?? "None"]
                .lexicographicallyPrecedes([b.model, b.packageFingerprint ?? "None", b.sourceRevision, b.sourceFingerprint, b.task, b.skillFingerprint ?? "None"])
        }
    }

    static func decode(_ data: Data, file: URL) throws -> Record {
        func invalid() -> ReadError { .init(kind: .invalidRecord, file: file) }
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { throw invalid() }
        func integer(_ key: String) -> Int? {
            guard let number = object[key] as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
                  !["d", "f"].contains(String(cString: number.objCType)),
                  let value = Int(number.stringValue), value >= 0 else { return nil }
            return value
        }
        func text(_ key: String) -> String? {
            guard let value = object[key] as? String, !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
            return value
        }
        func fingerprint(_ value: String?) -> Bool {
            guard let value else { return false }
            return value.utf8.count == 64 && value.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) }
        }
        guard integer("schemaVersion") == 1,
              let passedNumber = object["passed"] as? NSNumber, CFGetTypeID(passedNumber) == CFBooleanGetTypeID(),
              let runID = text("runID"), let model = text("model"), let task = text("task"),
              let revision = text("sourceRevision"), let source = text("sourceFingerprint"), fingerprint(source),
              let duration = object["durationSeconds"] as? NSNumber, CFGetTypeID(duration) != CFBooleanGetTypeID(),
              duration.doubleValue.isFinite, duration.doubleValue >= 0,
              let calls = integer("toolCalls"), let failedCalls = integer("failedToolCalls"), failedCalls <= calls else { throw invalid() }
        let passed = passedNumber.boolValue
        let package = object["packageFingerprint"] as? String
        let missingPackage = object["packageFingerprint"] == nil || object["packageFingerprint"] is NSNull
        guard fingerprint(package) || (!passed && missingPackage),
              passed || text("failureReason") != nil else { throw invalid() }
        if let reason = object["failureReason"], !(reason is NSNull), !(reason is String) { throw invalid() }
        // Older script fixtures omit evidence; real v1 writers include the array.
        guard object["evidence"] == nil || object["evidence"] is [String] else { throw invalid() }
        let skill = object["skillFingerprint"] as? String
        guard object["skillFingerprint"] == nil || object["skillFingerprint"] is NSNull || fingerprint(skill) else { throw invalid() }
        let verdict = object["verdict"] as? String
        guard object["verdict"] == nil || ["passed", "failed", "noOracle", "cancelled"].contains(verdict ?? ""),
              verdict == nil || (verdict == "passed") == passed else { throw invalid() }
        return Record(id: runID, identity: .init(model: model, packageFingerprint: package,
            sourceRevision: revision, sourceFingerprint: source, task: task, skillFingerprint: skill), passed: passed,
            durationSeconds: duration.doubleValue, toolCalls: calls, failedToolCalls: failedCalls,
            failureReason: object["failureReason"] as? String, evidence: object["evidence"] as? [String] ?? [], file: file, verdict: verdict)
    }

    /// Reveal files in Finder; never execute paths supplied by an evaluation.
    /// Resolve relative to its record and keep navigation inside the chosen root.
    static func evidenceURL(_ path: String, record: Record, directory: URL) -> URL? {
        guard !path.isEmpty, !path.hasPrefix("/"), !path.contains("\0"),
              !path.split(separator: "/", omittingEmptySubsequences: false).contains(where: { $0 == ".." || $0 == "." || $0.isEmpty }) else { return nil }
        let url = record.file.deletingLastPathComponent().appendingPathComponent(path)
        guard contained(url, in: directory),
              (try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true else { return nil }
        return url.resolvingSymlinksInPath()
    }

    static func contained(_ url: URL, in directory: URL) -> Bool {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath().pathComponents
        let path = url.standardizedFileURL.resolvingSymlinksInPath().pathComponents
        return path.count > root.count && path.starts(with: root)
    }
}
