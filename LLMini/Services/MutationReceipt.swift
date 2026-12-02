import CryptoKit
import Foundation

/// Mutation receipts retain the exact successfully changed path and operation for completion verification.
struct MutationReceipt: Codable, Hashable, Sendable {
    /// The tool call this write belongs to.
    let callID: UUID
    let relativePath: String
    /// `nil` when the file did not exist before, which distinguishes a creation
    /// from an overwrite without consulting the filesystem again.
    let previousDigest: String?
    let resultingDigest: String
    let resultingBytes: Int
    let committedAt: Date

    var createdFile: Bool { previousDigest == nil }

    /// A write that produced byte-identical content still committed, and is
    /// still evidence the tool ran — but it changed nothing, so a run cannot
    /// claim progress from it.
    var changedContents: Bool { previousDigest != resultingDigest }

    static func digest(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    init(
        callID: UUID,
        relativePath: String,
        previousContents: Data?,
        resultingContents: Data,
        committedAt: Date = .now
    ) {
        self.callID = callID
        self.relativePath = relativePath
        previousDigest = previousContents.map(Self.digest)
        resultingDigest = Self.digest(resultingContents)
        resultingBytes = resultingContents.count
        self.committedAt = committedAt
    }
}

/// The net file state produced by all committed receipts in one run.
///
/// A receipt proves that one write reached disk, but it does not prove that the
/// run still differs from where it started. Reducing in receipt order preserves
/// the first observed digest as the baseline and the last observed digest as
/// the current state, so `A -> B -> A` is not reported as progress.
struct RunNetMutationSnapshot: Codable, Hashable, Sendable {
    struct PathState: Codable, Hashable, Sendable {
        let relativePath: String
        let baselineDigest: String?
        let resultingDigest: String
        let resultingBytes: Int

        var changedContents: Bool { baselineDigest != resultingDigest }
    }

    /// Includes every path with a receipt, including paths whose contents
    /// returned to their baseline. Lexicographic path ordering keeps
    /// persistence, diagnostics, and tests deterministic regardless of
    /// dictionary order.
    let paths: [PathState]

    var changedPaths: [String] {
        paths.filter(\.changedContents).map(\.relativePath)
    }

    var hasChanges: Bool { paths.contains(where: \.changedContents) }

    init(receipts: [MutationReceipt]) {
        var statesByPath: [String: PathState] = [:]
        for receipt in receipts {
            let baseline: String?
            if let existing = statesByPath[receipt.relativePath] {
                // `nil` is a meaningful baseline for a file created during the
                // run, so it must not fall through to a later receipt's value.
                baseline = existing.baselineDigest
            } else {
                baseline = receipt.previousDigest
            }
            statesByPath[receipt.relativePath] = PathState(
                relativePath: receipt.relativePath,
                baselineDigest: baseline,
                resultingDigest: receipt.resultingDigest,
                resultingBytes: receipt.resultingBytes
            )
        }
        paths = statesByPath.values.sorted {
            $0.relativePath < $1.relativePath
        }
    }
}

/// Receipts for one run, written by the file tools' commit path and read by the
/// completion gate and the task board.
actor RunMutationLedger {
    private var receiptsByCall: [UUID: [MutationReceipt]] = [:]

    func record(_ receipt: MutationReceipt) {
        receiptsByCall[receipt.callID, default: []].append(receipt)
    }

    func receipts(for callID: UUID) -> [MutationReceipt] {
        receiptsByCall[callID] ?? []
    }

    func committed(_ callID: UUID) -> Bool {
        !(receiptsByCall[callID] ?? []).isEmpty
    }
}
