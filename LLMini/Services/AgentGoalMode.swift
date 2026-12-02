import Foundation

struct AgentGoalPolicy: Codable, Hashable, Sendable {
    static let durationRange: ClosedRange<TimeInterval> = 30...86_400
    static let stepsRange = 1...256
    static let attemptsRange = 1...256
    static let repeatedStateRange = 2...16
    static let defaultPolicy = try! AgentGoalPolicy()

    let maximumDurationSeconds: TimeInterval
    let maximumSteps: Int
    let maximumAttempts: Int
    let maximumRepeatedState: Int

    init(
        maximumDurationSeconds: TimeInterval = 1_800,
        maximumSteps: Int = 48,
        maximumAttempts: Int = 24,
        maximumRepeatedState: Int = 3
    ) throws {
        guard maximumDurationSeconds.isFinite,
              Self.durationRange.contains(maximumDurationSeconds),
              Self.stepsRange.contains(maximumSteps),
              Self.attemptsRange.contains(maximumAttempts),
              Self.repeatedStateRange.contains(maximumRepeatedState)
        else { throw AgentGoalStateError.invalidPolicy }
        self.maximumDurationSeconds = maximumDurationSeconds
        self.maximumSteps = maximumSteps
        self.maximumAttempts = maximumAttempts
        self.maximumRepeatedState = maximumRepeatedState
    }

    private enum CodingKeys: CodingKey {
        case maximumDurationSeconds, maximumSteps, maximumAttempts, maximumRepeatedState
    }

    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        do {
            try self.init(
                maximumDurationSeconds: values.decode(TimeInterval.self, forKey: .maximumDurationSeconds),
                maximumSteps: values.decode(Int.self, forKey: .maximumSteps),
                maximumAttempts: values.decode(Int.self, forKey: .maximumAttempts),
                maximumRepeatedState: values.decode(Int.self, forKey: .maximumRepeatedState)
            )
        } catch {
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath,
                debugDescription: "Invalid frozen Goal policy: \(error.localizedDescription)"))
        }
    }
}

enum AgentGoalStateError: Error, LocalizedError {
    case invalidPolicy
    case invalidProgress
    case invalidOutcome

    var errorDescription: String? {
        switch self {
        case .invalidPolicy: String(localized: "The saved Goal limits are invalid.")
        case .invalidProgress: String(localized: "The saved Goal progress is invalid.")
        case .invalidOutcome: String(localized: "The saved Goal outcome is invalid.")
        }
    }
}

struct AgentGoalOutcome: Codable, Hashable, Sendable {
    enum Kind: String, Codable, Hashable, Sendable, CaseIterable {
        case achieved, limitReached, blocked, error
    }
    enum Limit: String, Codable, Hashable, Sendable, CaseIterable {
        case time, steps, attempts
    }

    static let maximumReasonBytes = 4_096
    let kind: Kind
    let reason: String
    let limit: Limit?

    init(kind: Kind, reason: String, limit: Limit? = nil) throws {
        guard !reason.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              !reason.contains("\0"), reason.utf8.count <= Self.maximumReasonBytes,
              (kind == .limitReached) == (limit != nil)
        else { throw AgentGoalStateError.invalidOutcome }
        self.kind = kind
        self.reason = reason
        self.limit = limit
    }

    private enum CodingKeys: CodingKey { case kind, reason, limit }

    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        do {
            try self.init(kind: values.decode(Kind.self, forKey: .kind),
                reason: values.decode(String.self, forKey: .reason),
                limit: values.decodeIfPresent(Limit.self, forKey: .limit))
        } catch {
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath,
                debugDescription: "Invalid Goal outcome: \(error.localizedDescription)"))
        }
    }
}

/// The clock starts when execution is admitted, not when a request is queued.
/// All reservations and the deadline survive interruption. Provider receipts,
/// approval grants and cancellation remain owned by the existing runtime.
struct AgentGoalProgress: Codable, Hashable, Sendable {
    static let maximumSignatureBytes = 512
    static let maximumSummaryBytes = 4_096

    let policy: AgentGoalPolicy
    let startedAt: Date
    let deadline: Date
    private(set) var lastObservedAt: Date
    private(set) var reservedSteps: Int = 0
    private(set) var reservedAttempts: Int = 0
    private(set) var lastVerifiedStep: Int = 0
    private(set) var lastProgressSignature: String?
    private(set) var consecutiveUnchangedSteps: Int = 0
    private(set) var lastVerificationSummary: String?
    private(set) var outcome: AgentGoalOutcome?

    init(policy: AgentGoalPolicy = .defaultPolicy, startedAt: Date) throws {
        let deadline = startedAt.addingTimeInterval(policy.maximumDurationSeconds)
        guard startedAt.timeIntervalSinceReferenceDate.isFinite,
              deadline.timeIntervalSinceReferenceDate.isFinite,
              deadline > startedAt
        else { throw AgentGoalStateError.invalidProgress }
        self.policy = policy
        self.startedAt = startedAt
        self.deadline = deadline
        self.lastObservedAt = startedAt
    }

    /// Persist a successful reservation before entering model generation.
    @discardableResult
    mutating func reserveAttempt(at now: Date) -> Bool {
        guard checkTime(at: now) else { return false }
        guard reservedSteps < policy.maximumSteps else {
            setLimit(.steps)
            return false
        }
        guard reservedAttempts < policy.maximumAttempts else {
            setLimit(.attempts)
            return false
        }
        reservedAttempts += 1
        return true
    }

    /// An admitted final model pass retains its step allowance; exhausting the
    /// generation budget must not disable that pass's already-generated calls.
    @discardableResult
    mutating func reserveStep(at now: Date) -> Bool {
        guard checkTime(at: now) else { return false }
        guard reservedSteps < policy.maximumSteps else {
            setLimit(.steps)
            return false
        }
        reservedSteps += 1
        return true
    }

    /// Wall time deliberately includes approvals, pause and app downtime.
    /// Clock rollback cannot replenish a persisted budget.
    @discardableResult
    mutating func checkTime(at now: Date) -> Bool {
        guard outcome == nil else { return false }
        guard now.timeIntervalSinceReferenceDate.isFinite,
              now >= lastObservedAt else {
            setOutcome(.error, reason: "The system clock moved backwards or became invalid. Start a new Goal task.")
            return false
        }
        lastObservedAt = now
        guard now < deadline else {
            setLimit(.time)
            return false
        }
        return true
    }

    /// The owner supplies a signature of current verified facts, never tool
    /// IDs, timestamps or a model's completion claim. A reservation can count
    /// toward repeated state only once, even if completion is reviewed again.
    @discardableResult
    mutating func verify(
        satisfied: Bool,
        signature: String,
        summary: String,
        afterStep: Bool,
        at now: Date
    ) -> AgentGoalOutcome? {
        guard checkTime(at: now) else { return outcome }
        guard !signature.isEmpty, !signature.contains("\0"),
              signature.utf8.count <= Self.maximumSignatureBytes,
              !summary.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              !summary.contains("\0"), summary.utf8.count <= Self.maximumSummaryBytes
        else {
            setOutcome(.error, reason: "Goal verification returned invalid evidence.")
            return outcome
        }
        lastVerificationSummary = summary
        let countsStep = afterStep && reservedSteps > lastVerifiedStep
        if lastProgressSignature == signature {
            if countsStep { consecutiveUnchangedSteps += 1 }
        } else {
            lastProgressSignature = signature
            consecutiveUnchangedSteps = countsStep ? 1 : 0
        }
        if countsStep { lastVerifiedStep = reservedSteps }

        // The last permitted action can achieve the Goal. Time expiry is
        // checked first, so finishing after the durable deadline cannot.
        if satisfied {
            setOutcome(.achieved, reason: summary)
        } else if reservedSteps >= policy.maximumSteps {
            setLimit(.steps)
        } else if countsStep && consecutiveUnchangedSteps >= policy.maximumRepeatedState {
            setOutcome(.blocked, reason: summary)
        }
        return outcome
    }

    mutating func fail(reason: String, at now: Date) {
        guard checkTime(at: now) else { return }
        let validReason = !reason.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && !reason.contains("\0") && reason.utf8.count <= AgentGoalOutcome.maximumReasonBytes
        setOutcome(.error, reason: validReason ? reason : "Goal execution failed without a valid diagnostic.")
    }

    /// A verification success is provisional until the completion fence saves
    /// it. Rejected evidence or a failed final save may revoke only that success;
    /// other terminal outcomes and every consumed budget remain unchanged.
    mutating func invalidateAchievement(reason: String, at now: Date) {
        guard outcome?.kind == .achieved else { return }
        outcome = nil
        fail(reason: reason, at: now)
    }

    /// Explicit foreground Resume may recheck changed external facts. It does
    /// not grant more time, steps or attempts, or forget the blocked signature.
    @discardableResult
    mutating func clearBlockedForResume(at now: Date) -> Bool {
        guard outcome?.kind == .blocked else { return false }
        outcome = nil
        return checkTime(at: now)
    }

    private mutating func setLimit(_ limit: AgentGoalOutcome.Limit) {
        let reason: String
        switch limit {
        case .time: reason = "The Goal elapsed-time limit was reached."
        case .steps: reason = "The Goal execution-step limit was reached."
        case .attempts: reason = "The Goal generation-attempt limit was reached."
        }
        setOutcome(.limitReached, reason: reason, limit: limit)
    }

    private mutating func setOutcome(
        _ kind: AgentGoalOutcome.Kind,
        reason: String,
        limit: AgentGoalOutcome.Limit? = nil
    ) {
        // Every caller supplies validated or fixed bounded diagnostics.
        outcome = try! AgentGoalOutcome(kind: kind, reason: reason, limit: limit)
    }

    private enum CodingKeys: CodingKey {
        case policy, startedAt, deadline, lastObservedAt, reservedSteps, reservedAttempts
        case lastVerifiedStep, lastProgressSignature, consecutiveUnchangedSteps
        case lastVerificationSummary, outcome
    }

    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        policy = try values.decode(AgentGoalPolicy.self, forKey: .policy)
        startedAt = try values.decode(Date.self, forKey: .startedAt)
        deadline = try values.decode(Date.self, forKey: .deadline)
        lastObservedAt = try values.decode(Date.self, forKey: .lastObservedAt)
        reservedSteps = try values.decode(Int.self, forKey: .reservedSteps)
        reservedAttempts = try values.decode(Int.self, forKey: .reservedAttempts)
        lastVerifiedStep = try values.decode(Int.self, forKey: .lastVerifiedStep)
        lastProgressSignature = try values.decodeIfPresent(String.self, forKey: .lastProgressSignature)
        consecutiveUnchangedSteps = try values.decode(Int.self, forKey: .consecutiveUnchangedSteps)
        lastVerificationSummary = try values.decodeIfPresent(String.self, forKey: .lastVerificationSummary)
        outcome = try values.decodeIfPresent(AgentGoalOutcome.self, forKey: .outcome)
        let validSignature = lastProgressSignature.map {
            !$0.isEmpty && !$0.contains("\0") && $0.utf8.count <= Self.maximumSignatureBytes
        } ?? true
        let validSummary = lastVerificationSummary.map {
            !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                && !$0.contains("\0") && $0.utf8.count <= Self.maximumSummaryBytes
        } ?? true
        let valid = [startedAt, deadline, lastObservedAt].allSatisfy {
            $0.timeIntervalSinceReferenceDate.isFinite
        } && deadline == startedAt.addingTimeInterval(policy.maximumDurationSeconds)
            && deadline > startedAt && lastObservedAt >= startedAt
            && (0...policy.maximumSteps).contains(reservedSteps)
            && (0...policy.maximumAttempts).contains(reservedAttempts)
            && (0...reservedSteps).contains(lastVerifiedStep)
            && (0...lastVerifiedStep).contains(consecutiveUnchangedSteps)
            && (lastVerifiedStep == 0 || lastProgressSignature != nil)
            && (lastProgressSignature != nil || consecutiveUnchangedSteps == 0)
            && (lastProgressSignature == nil) == (lastVerificationSummary == nil)
            && validSignature && validSummary
            && (outcome?.kind != .achieved || (lastVerificationSummary != nil && lastObservedAt < deadline))
            && (outcome?.kind != .blocked || consecutiveUnchangedSteps >= policy.maximumRepeatedState)
            && ((outcome?.kind != .achieved && outcome?.kind != .blocked)
                || outcome?.reason == lastVerificationSummary)
            && (outcome?.limit != .steps || reservedSteps == policy.maximumSteps)
            && (outcome?.limit != .attempts || reservedAttempts == policy.maximumAttempts)
            && (outcome?.limit != .time || lastObservedAt >= deadline)
            && (outcome?.limit == .time || lastObservedAt < deadline)
        guard valid else {
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath,
                debugDescription: "Invalid durable Goal progress."))
        }
    }
}
