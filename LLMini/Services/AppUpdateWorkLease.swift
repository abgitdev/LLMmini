import Foundation

/// Reversible quiescence. Normal Quit owns final shutdown; failed preparation
/// leaves both runtimes available for the user's explicit Resume.
@MainActor
final class AppUpdateWorkLease {
    private let releaseOperation: @MainActor () -> Void
    private var released = false
    init(release: @escaping @MainActor () -> Void) { releaseOperation = release }
    func release() { guard !released else { return }; released = true; releaseOperation() }

    static func blockAdmission(lanes: [(ChatController, RuntimeCoordinator)], scheduler: ScheduledTaskCoordinator?,
                               knowledge: KnowledgeApplicationCoordinator?) -> AppUpdateWorkLease {
        scheduler?.suspendAdmission(); knowledge?.suspendUpdateAdmission()
        for (controller, runtime) in lanes { controller.suspendAdmission(); runtime.suspendUpdateAdmission() }
        return AppUpdateWorkLease {
            for (controller, runtime) in lanes { runtime.resumeUpdateAdmission(); controller.resumeAdmission() }
            knowledge?.resumeUpdateAdmission(); scheduler?.resumeAdmission()
        }
    }

    static func acquire(lanes: [(ChatController, RuntimeCoordinator)], scheduler: ScheduledTaskCoordinator?,
                        knowledge: KnowledgeApplicationCoordinator?, owners: DualModelRuntimeOwners?) async throws -> AppUpdateWorkLease {
        // Configuration has a caller-owned task rather than a cancellable run.
        // Refuse before changing anything; the user can retry once it finishes.
        guard knowledge?.configurationBusy != true else { throw AppUpdateFailure.busy }
        let lease = blockAdmission(lanes: lanes, scheduler: scheduler, knowledge: knowledge)
        do {
            let captured = lanes.map { controller, runtime in
                (controller, runtime, controller.activeHandle, controller.activeRunReference,
                 controller.activeRunUsesStructuredRuntime)
            }
            // Signal every lane before awaiting any of them.
            for (controller, runtime, handle, _, structured) in captured where handle != nil {
                if structured { _ = controller.pause(using: runtime) }
                else { _ = controller.stop(using: runtime) }
            }
            var failure: Error?
            for (controller, runtime, handle, reference, structured) in captured {
                do {
                    if let handle {
                        let outcome = try await runtime.wait(for: handle)
                        if case .failed = outcome { throw AppUpdateFailure.busy }
                        if structured {
                            guard let reference else { throw AppUpdateFailure.busy }
                            let record = try reference.resolve()
                            if outcome == .cancelled { guard record.status == .pausedByUser else { throw AppUpdateFailure.busy } }
                            else { guard !record.status.retainsLoadedModel, record.status != .failed else { throw AppUpdateFailure.busy } }
                            try reference.thread.session.save(operation: "save paused runs before update")
                        }
                    }
                } catch { if failure == nil { failure = error } }
                await controller.waitForResumePreparation()
                if controller.activeHandle != nil || controller.isGenerating || controller.ownedMutationFailure != nil || controller.agentPersistenceWarning != nil {
                    if failure == nil { failure = AppUpdateFailure.busy }
                }
            }
            await scheduler?.waitForPreparation()
            await knowledge?.cancelAndJoin()
            guard knowledge?.configurationBusy != true, owners?.admission.hasAuxiliaryReservation != true,
                  lanes.allSatisfy({ !$0.1.runtimeOperationActive && !$0.1.runSupervisor.hasActiveRun }) else { throw AppUpdateFailure.busy }
            if let failure { throw failure }
            try GitChildControl.requireCompletedCleanup()
            try Task.checkCancellation(); return lease
        } catch { lease.release(); throw error }
    }
}
