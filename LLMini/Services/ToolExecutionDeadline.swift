import Foundation

/// Only the app's visible approval boundary may suspend execution budgets.
/// A nested tool inherits all enclosing budgets, including the parent action
/// clock, so a child permission sheet does not consume either deadline.
protocol ToolExecutionBudget: Actor {
    func suspend(token: UUID) -> Bool
    func resume(token: UUID)
}

enum ToolExecutionDeadlineScope {
    @TaskLocal static var active: [any ToolExecutionBudget] = []

    @MainActor
    static func withSuspended<T: Sendable>(
        _ operation: @MainActor @Sendable () async throws -> T
    ) async throws -> T {
        let token = UUID()
        AgentPlanning.activeClock?.suspend(token)
        defer { AgentPlanning.activeClock?.resume(token) }
        var suspended: [any ToolExecutionBudget] = []
        do {
            try Task.checkCancellation()
            for budget in active {
                guard await budget.suspend(token: token) else {
                    throw CancellationError()
                }
                suspended.append(budget)
            }
            try Task.checkCancellation()
            let result = try await operation()
            for budget in suspended.reversed() { await budget.resume(token: token) }
            return result
        } catch {
            for budget in suspended.reversed() { await budget.resume(token: token) }
            throw error
        }
    }
}
