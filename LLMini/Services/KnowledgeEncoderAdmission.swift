import Foundation

/// Required dependency of the concrete encoder, not a working substitute for
/// item11 accounting. No permissive/default implementation is supplied.
/// Implemented by the app-issued ManagedEncoderMemoryBridge in retrievalText mode.
/// No unaccounted legacy primary can coexist with this auxiliary reservation.
struct KnowledgeEncoderReservation: Equatable, Sendable { let ownerID: UUID, leaseID: UUID }
enum KnowledgeEncoderPurpose: Sendable { case indexBuild, query }
struct KnowledgeEncoderBudget: Sendable {
    // Fixed first envelope also covers dequantized/random initialization and
    // text/vector staging, rather than crediting compressed file bytes as RAM.
    let residentBytes: UInt64 = 2 * 1_073_741_824
    let loadPeakBytes: UInt64 = 4 * 1_073_741_824
    let queryWorkspaceBytes: UInt64 = 1_342_177_280
}
@MainActor
protocol KnowledgeEncoderAdmission: AnyObject, Sendable {
    func reserve(package: KnowledgeEmbeddingPackage, budget: KnowledgeEncoderBudget,
                 purpose: KnowledgeEncoderPurpose) async throws -> KnowledgeEncoderReservation
    func beginNativeLoad(_ lease: KnowledgeEncoderReservation) throws
    func completeLoadAfterJoin(_ lease: KnowledgeEncoderReservation, measuredWeightBytes: UInt64) throws
    func beginQuery(_ lease: KnowledgeEncoderReservation) throws
    func finishQueryAfterJoin(_ lease: KnowledgeEncoderReservation) throws
    func releaseAfterNativeJoin(_ lease: KnowledgeEncoderReservation) async throws
}
// Required bridge semantics: one immutable app owner; unique unrecycled lease;
// exact package/config binding; fresh aggregate/physical/cache/pressure checks;
// heavyweight load only with both native owners idle. Explicit retrievalText
// entry requires BOTH owners fully unloaded first; later reservations may
// coexist with the idle ACCOUNTED primary, including its full retained budget.
// Legacy resident weight is never inferred, converted, unloaded or credited.
// Parent task cancellation cannot release a lease before native eval/load joins.
