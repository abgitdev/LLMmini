import AppKit

/// What a quit that did not happen was for. The notice names what was not
/// done and what to do about it: after a restart or an update that could not
/// start, quitting again would not bring it back.
enum QuitPurpose: Equatable {
    /// Another process or the Quit command asked LLMmini to quit.
    case quit
    /// LLMmini was restarting itself: a new language, a permission.
    case restart
    /// An update was ready to be installed.
    case update
    /// The user asked to uninstall LLMmini.
    case uninstall
}

/// Why LLMmini did not quit. Every "do not terminate" answer the user did not
/// choose themselves is shown with one of these.
enum QuitRefusal: Equatable {
    /// An earlier quit ran out of time and the work it stopped is still finishing.
    case stillStopping
    /// A service, a program LLMmini started or the final save did not finish.
    /// `detail` is the specific, already localized reason when the app's own
    /// shutdown handlers gave one.
    case workDidNotStop(detail: String?)
    /// A sheet LLMmini may not close is open, so the quit was not attempted:
    /// AppKit ignores `terminate` while a sheet is attached. Also the last
    /// line of defence when AppKit returns from `terminate` without having
    /// asked the delegate for any other reason.
    case blockedByOpenRequest(QuitPurpose)
    /// The request came while an app-modal alert or panel was open and waited
    /// for it longer than a request stays good. It was dropped when the
    /// dialog closed: whoever asked that long ago has given up, and nothing
    /// would reopen the app.
    case askedDuringDialog(QuitPurpose)

    /// Catalog keys; their entries in Localizable.xcstrings are marked manual.
    var titleKey: String {
        switch self {
        case .stillStopping: "LLMmini is still stopping"
        case .workDidNotStop: "LLMmini did not quit"
        case .blockedByOpenRequest(.quit): "LLMmini was asked to quit"
        case .askedDuringDialog(.quit): "LLMmini did not quit"
        case .blockedByOpenRequest(.restart), .askedDuringDialog(.restart): "LLMmini did not restart"
        case .blockedByOpenRequest(.update), .askedDuringDialog(.update): "The update was not installed"
        case .blockedByOpenRequest(.uninstall), .askedDuringDialog(.uninstall): "LLMmini did not quit"
        }
    }

    /// Nil when the text is the handlers' own `detail`.
    var messageKey: String? {
        switch self {
        case .stillStopping:
            "Quitting was cancelled because local work has not finished stopping. LLMmini is keeping that work under control. Choose Quit again after it finishes."
        case .workDidNotStop(let detail):
            detail == nil ? "LLMmini stayed open because work it started has not stopped yet. Choose Quit again in a moment." : nil
        case .blockedByOpenRequest(.quit):
            "Answer or close the open request first, then quit LLMmini again."
        case .blockedByOpenRequest(.restart):
            "Answer or close the open request first, then restart LLMmini again."
        case .blockedByOpenRequest(.update):
            "Answer or close the open request first, then start the update again."
        case .askedDuringDialog(.quit):
            "It was asked to quit while a dialog was open. Quit LLMmini again if you still want to."
        case .askedDuringDialog(.restart):
            "A dialog was open when LLMmini was about to restart. Restart LLMmini again."
        case .askedDuringDialog(.update):
            "A dialog was open when the update was about to be installed. Start the update again."
        case .blockedByOpenRequest(.uninstall), .askedDuringDialog(.uninstall):
            "LLMmini stayed open, so nothing was removed. Try again when the work has stopped."
        }
    }

    var title: String { String(localized: String.LocalizationValue(titleKey)) }

    var message: String {
        if case .workDidNotStop(let detail?) = self { return detail }
        return messageKey.map { String(localized: String.LocalizationValue($0)) } ?? ""
    }
}

/// The alerts of the quit path.
@MainActor
enum QuitAlerts {
    private static var showing: [QuitRefusal] = []

    /// "A model is still working". True means Stop and Quit.
    static func confirmStoppingWork() -> Bool {
        let alert = NSAlert()
        alert.messageText = String(localized: "A model is still working")
        alert.informativeText = String(localized: "Quitting stops the current run. Work finished so far is kept.")
        alert.addButton(withTitle: String(localized: "Keep Working"))
        alert.addButton(withTitle: String(localized: "Stop and Quit"))
        // The request may come from another app while LLMmini is in the background.
        if !NSApp.isActive { NSApp.activate() }
        return alert.runModal() == .alertSecondButtonReturn
    }

    /// One alert per reason at a time. A standard alert would wait behind a
    /// sheet that is already open; a critical one is presented above it, as
    /// `ModelMemoryConfirmation` relies on.
    static func explain(_ refusal: QuitRefusal) {
        guard !showing.contains(refusal) else { return }
        showing.append(refusal)
        let alert = NSAlert()
        alert.alertStyle = .critical
        alert.messageText = refusal.title
        alert.informativeText = refusal.message
        alert.addButton(withTitle: String(localized: "OK"))
        if !NSApp.isActive { NSApp.activate() }
        if let window = ModelMemoryConfirmation.presentationWindow(
            key: NSApp.keyWindow, main: NSApp.mainWindow, windows: NSApp.windows) {
            // The notice is a sheet itself. It must never be what stops the
            // next quit request, so the quit path may close it; the same
            // reason can then be shown again at once.
            let sheet = alert.window
            let registration = QuitClosableSheets.shared.register(window: sheet) { [weak window] in
                showing.removeAll { $0 == refusal }
                if sheet.sheetParent != nil { window?.endSheet(sheet) }
            }
            alert.beginSheetModal(for: window) { _ in
                QuitClosableSheets.shared.unregister(registration)
                showing.removeAll { $0 == refusal }
            }
        } else {
            alert.runModal()
            showing.removeAll { $0 == refusal }
        }
    }
}

@MainActor
final class ApplicationDelegate: NSObject, NSApplicationDelegate {
    static private(set) weak var current: ApplicationDelegate?

    typealias ShutdownHandler = @MainActor () async -> Bool
    typealias ReplyHandler = @MainActor (Bool) -> Void
    typealias FinalizationHandler = @MainActor () throws -> Void

    /// The AppKit side of the quit path. Tests replace it, so that no test host
    /// quits, blocks in a modal alert or answers an Apple event.
    @MainActor
    struct Actions {
        /// `NSApplication.terminate`: asks `applicationShouldTerminate` and
        /// exits when it agrees. It returns only when the app stays open.
        var terminate: @MainActor () -> Void
        /// Asks "A model is still working"; true means Stop and Quit.
        var confirmStoppingWork: @MainActor () -> Bool
        /// Shows why LLMmini did not quit. It may be an app-modal alert that
        /// returns only when the user has clicked OK, so the delegate calls it
        /// through `onRunLoop`, after whoever asked has been answered.
        var explain: @MainActor (QuitRefusal) -> Void
        /// True while an app-modal alert or panel owns the app.
        var isAppModal: @MainActor () -> Bool
        /// The sheets of the app's windows. AppKit ignores `terminate` unless
        /// there are none.
        var attachedSheets: @MainActor () -> QuitClosableSheets.Attached
        /// Runs the work from the main run loop in its default mode: after an
        /// app-modal session has ended, and outside every Swift job. AppKit
        /// enters a nested event loop for `terminateLater`, and a surrounding
        /// Swift job would keep the main-actor shutdown from being serviced.
        var onRunLoop: @MainActor (@escaping @MainActor @Sendable () -> Void) -> Void
        /// Suspends the reply to the quit Apple event being handled and returns
        /// how to send it later; nil when no Apple event is being handled.
        var holdAppleEventReply: @MainActor () -> (@MainActor (_ cancelled: Bool) -> Void)?
        /// How long one layer of sheets gets to leave the screen before the
        /// request is given up and explained.
        var sheetCloseTimeout: Duration
        /// How long a sheet LLMmini may not close is given to go by itself. It
        /// may be a dialog the user has just answered and that is still
        /// leaving the screen: a restart is asked from one.
        var sheetLeaveGrace: Duration
        /// How long a request stays good while it waits for an app-modal
        /// alert or panel to close. The user may leave an Open panel up for
        /// minutes. By then the sender has given up and nothing would reopen
        /// the app, so an older request is dropped and the user is told.
        var requestLifetime: Duration = .seconds(30)

        static var appKit: Actions {
            Actions(
                terminate: { NSApp.terminate(nil) },
                confirmStoppingWork: { QuitAlerts.confirmStoppingWork() },
                explain: { QuitAlerts.explain($0) },
                isAppModal: { NSApp.modalWindow != nil },
                attachedSheets: { QuitClosableSheets.shared.attached(in: NSApp.windows) },
                onRunLoop: { work in
                    RunLoop.main.perform(inModes: [.default]) { MainActor.assumeIsolated { work() } }
                },
                holdAppleEventReply: {
                    let manager = NSAppleEventManager.shared()
                    guard let suspension = manager.suspendCurrentAppleEvent() else { return nil }
                    return { cancelled in
                        let reply = manager.replyAppleEvent(forSuspensionID: suspension)
                        if cancelled { ApplicationDelegate.markCancelled(reply) }
                        manager.resume(withSuspensionID: suspension)
                    }
                },
                sheetCloseTimeout: .seconds(2),
                sheetLeaveGrace: .milliseconds(600))
        }

        /// Never quits, asks or shows anything, and keeps working when asked:
        /// the default of the test-seam initializer.
        static var inert: Actions {
            Actions(terminate: {}, confirmStoppingWork: { false }, explain: { _ in }, isAppModal: { false },
                    attachedSheets: { .nothing }, onRunLoop: { work in work() }, holdAppleEventReply: { nil },
                    sheetCloseTimeout: .seconds(2), sheetLeaveGrace: .milliseconds(600))
        }
    }

    private enum TerminationState: Equatable {
        case idle
        case pending(UUID)
        case draining(UUID)
        case approved
    }

    private let backgroundProcesses: TerminalBackgroundProcesses
    var actions: Actions
    private var pendingRelaunch: (@MainActor () -> Void)?
    private var pendingHandoff: (purpose: QuitPurpose, launch: @MainActor () -> Void, cancelled: @MainActor () -> Void)?

    /// One hand-off at a time: an update and an uninstall never run together.
    func requestTerminationHandoff(purpose: QuitPurpose = .update, launch: @escaping @MainActor () -> Void,
        cancelled: @escaping @MainActor () -> Void) throws {
        guard case .idle = terminationState, pendingHandoff == nil else { throw AppUpdateFailure.busy }
        pendingHandoff = (purpose, launch, cancelled)
    }

    var hasPendingHandoff: Bool { pendingHandoff != nil }

    private func cancelHandoff() {
        let cancelled = pendingHandoff?.cancelled
        pendingHandoff = nil
        cancelled?()
    }
    private var backgroundShutdown: Task<Bool, Never>?
    private var terminationState: TerminationState = .idle
    private var shutdownHandler: ShutdownHandler?
    private var finalizationHandler: FinalizationHandler?
    private var cancelledHandler: (@MainActor () -> Void)?
    private var approvedHandler: (@MainActor () async -> Void)?
    private var pendingReply: ReplyHandler?
    private var pendingDelayNotice: (@MainActor () -> Void)?
    private var deadlineTask: Task<Void, Never>?
    private var refusalReason: String?
    private let terminationReplyTimeout: Duration

    override init() {
        terminationReplyTimeout = .seconds(10)
        backgroundProcesses = .shared
        actions = .appKit
        super.init()
        Self.current = self
    }

    init(terminationReplyTimeout: Duration, backgroundProcesses: TerminalBackgroundProcesses = .shared,
         actions: Actions = .inert) {
        self.terminationReplyTimeout = terminationReplyTimeout
        self.backgroundProcesses = backgroundProcesses
        self.actions = actions
        super.init()
        Self.current = self
    }

    func requestRelaunch(launch: @escaping @MainActor () -> Void = { AppLanguagePolicy.startRelaunchHelper() }) {
        switch terminationState {
        case .idle, .pending: if pendingRelaunch == nil { pendingRelaunch = launch }
        case .draining, .approved: break
        }
    }

    func applicationWillFinishLaunching(_ notification: Notification) {
        installOutsideQuitHandler()
    }

    /// Once more after launch, in case AppKit registered its own handlers in between.
    func applicationDidFinishLaunching(_ notification: Notification) {
        installOutsideQuitHandler()
    }

    func applicationWillTerminate(_ notification: Notification) {
        _ = backgroundProcesses.approvedTerminationSweep()
        let handoff = pendingHandoff
        pendingHandoff = nil
        handoff?.launch()
        let launch = handoff == nil ? pendingRelaunch : nil
        pendingRelaunch = nil
        launch?()
    }

    func applicationShouldSaveApplicationState(_ sender: NSApplication) -> Bool {
        false
    }

    func applicationShouldRestoreApplicationState(_ sender: NSApplication) -> Bool {
        false
    }

    /// Preparation must retain volatile data and leave services reusable. Only
    /// the synchronous finalizer may destroy it, after every async drain and the
    /// AppKit deadline have agreed to terminate. No suspension separates that
    /// finalizer from irrevocable approval.
    func install(
        finalize: @escaping FinalizationHandler = {},
        cancelled: @escaping @MainActor () -> Void = {},
        approved: @escaping @MainActor () async -> Void = {},
        shutdown: @escaping ShutdownHandler
    ) {
        guard case .idle = terminationState, shutdownHandler == nil else { return }
        shutdownHandler = shutdown
        finalizationHandler = finalize
        cancelledHandler = cancelled
        approvedHandler = approved
    }

    static var workInProgress: (@MainActor () -> Bool)?

    func applicationShouldTerminate(
        _ sender: NSApplication
    ) -> NSApplication.TerminateReply {
        decideTermination { shouldTerminate in
            sender.reply(toApplicationShouldTerminate: shouldTerminate)
        }
    }

    /// Everything `applicationShouldTerminate(_:)` decides, without AppKit's
    /// reply: the question about running work, then the shutdown. Tests enter
    /// here, so the real question logic runs and no host is told to quit.
    func decideTermination(reply: @escaping ReplyHandler) -> NSApplication.TerminateReply {
        terminateDecisions += 1
        if case .idle = terminationState, Self.workInProgress?() == true {
            guard actions.confirmStoppingWork() else {
                // The user keeps working. That answers every quit request, one
                // that arrived while the question was open included: it must
                // not bring the question back, nor quit the app later.
                quitRequested = false
                quitRequestedAt = nil
                quitWaitedForDialog = false
                // A restart or an update that asked for this quit is off as
                // well: a later, unrelated Quit must not relaunch the app or
                // install anything.
                pendingRelaunch = nil
                cancelHandoff()
                return .terminateCancel
            }
        }
        // This attempt also answers a quit request that was still waiting.
        quitRequested = false
        SpeechPlayback.shared.stop()
        return beginTermination(onDelay: { [weak self] in self?.explainLater(.stillStopping) }, reply: reply)
    }

    /// Test seam for AppKit's synchronous termination callback.
    /// Production code replies through `applicationShouldTerminate(_:)` above.
    ///
    /// `onDelay` tells the user that this request was turned down because
    /// earlier work is still stopping: at the deadline, and for every request
    /// repeated before that work has finished.
    func beginTermination(
        onDelay: @escaping @MainActor () -> Void = {},
        reply: @escaping ReplyHandler
    ) -> NSApplication.TerminateReply {
        switch terminationState {
        case .approved:
            return .terminateNow

        case .pending:
            return .terminateLater

        case .draining:
            // The original async operation still owns all native/process work.
            // A repeated Quit neither starts another shutdown nor waits on AppKit.
            onDelay()
            return .terminateCancel

        case .idle:
            backgroundShutdown = backgroundProcesses.shutdown()
            guard shutdownHandler != nil || backgroundProcesses.hasOwnedWork else { return .terminateNow }

            LocalLifecycleJournal.shared.record(.shutdownRequested)
            let attemptID = UUID()
            terminationState = .pending(attemptID)
            pendingReply = reply
            pendingDelayNotice = onDelay
            refusalReason = nil

            Task { @MainActor [self] in
                await completeTermination(attemptID: attemptID)
            }
            let timeout = terminationReplyTimeout
            deadlineTask = Task { @MainActor [weak self] in
                do { try await Task.sleep(for: timeout) }
                catch { return }
                self?.cancelPendingQuit(attemptID: attemptID)
            }
            return .terminateLater
        }
    }

    /// The app's own shutdown handlers call this with the specific reason just
    /// before they turn a quit down (return false or throw). The delegate shows
    /// it when it cancels that quit; a refusal without one gets the general
    /// reason, so none is silent.
    func noteRefusalReason(_ reason: String) {
        switch terminationState {
        case .pending, .draining: refusalReason = reason
        case .idle, .approved: explainLater(.workDidNotStop(detail: reason))
        }
    }

    /// Every notice of the quit path goes this way: from the run loop, after
    /// whoever asked has been answered, and outside every Swift job. The
    /// notice may be an app-modal alert. Shown where the refusal is decided,
    /// it would keep the sender of a quit Apple event waiting until the user
    /// had clicked OK, and inside a main-actor job it would hold up all other
    /// main-actor work for as long.
    private func explainLater(_ refusal: QuitRefusal) {
        actions.onRunLoop { [weak self] in self?.actions.explain(refusal) }
    }

#if DEBUG
    /// Exercise the deadline transition without requiring a retry to beat a
    /// millisecond timer on a busy test host.
    func expirePendingQuitForTesting() {
        guard case .pending(let attemptID) = terminationState else { return }
        deadlineTask?.cancel()
        cancelPendingQuit(attemptID: attemptID)
    }
#endif

    private func cancelPendingQuit(attemptID: UUID) {
        guard terminationState == .pending(attemptID), let reply = pendingReply else { return }
        LocalLifecycleJournal.shared.record(.shutdownDeferred)
        terminationState = .draining(attemptID)
        let notice = pendingDelayNotice
        pendingReply = nil
        pendingDelayNotice = nil
        deadlineTask = nil
        // A deadline cancels the Quit request, never declares unfinished native
        // work joined or safely saved. The original completion remains owned.
        pendingRelaunch = nil
        cancelHandoff()
        reply(false)
        notice?()
    }

    private func completeTermination(attemptID: UUID) async {
        let servicesStopped = await shutdownHandler?() ?? true
        let childrenStopped = await backgroundShutdown?.value ?? true
        guard terminationState == .pending(attemptID)
                || terminationState == .draining(attemptID) else { return }

        // A flush can itself cross the AppKit deadline. Recheck the live state
        // after this last suspension, before touching any volatile data.
        await LocalLifecycleJournal.shared.flush(timeout: 0.25)
        let mayFinalize = terminationState == .pending(attemptID)
            && servicesStopped && childrenStopped
        deadlineTask?.cancel()
        deadlineTask = nil
        backgroundShutdown = nil
        let reply = pendingReply
        pendingReply = nil
        pendingDelayNotice = nil

        var shouldTerminate = false
        if mayFinalize {
            do {
                try finalizationHandler?()
                shouldTerminate = true
            } catch {
                // A failed finalizer must retain temporary chats/session facts.
                // Its app-owned handler names the specific storage error.
            }
        }
        if shouldTerminate {
            terminationState = .approved
            refusalReason = nil
            // Actor-owned volatile caches may now be released too. Quit is
            // irrevocably approved and its deadline can no longer reject it.
            await approvedHandler?()
            LocalLifecycleJournal.shared.record(.shutdownCompleted)
            await LocalLifecycleJournal.shared.flush(timeout: 0.25)
            reply?(true)
        } else {
            pendingRelaunch = nil
            cancelHandoff()
            backgroundProcesses.cancelShutdown()
            cancelledHandler?()
            terminationState = .idle
            LocalLifecycleJournal.shared.record(.shutdownDeferred)
            let reason = refusalReason
            refusalReason = nil
            // The deadline already replied false and cleared this callback.
            reply?(false)
            // It also explained itself then. Otherwise this is the only place
            // the user learns why the app is still open.
            if reply != nil || reason != nil { explainLater(.workDidNotStop(detail: reason)) }
        }
    }

    // MARK: - Quit requests

    /// Where a quit request comes from.
    enum QuitOrigin {
        /// Another process, through the quit Apple event: "Quit & Reopen" in
        /// System Settings, the Dock, logging out.
        case outside
        /// The Quit command of the app menu.
        case menu
        /// LLMmini itself: a restart, an update, the startup failure window.
        case app
    }

    enum QuitRequestAnswer: Equatable {
        /// LLMmini is acting on the request: a quit is being decided, or it
        /// will be once the sheets it may close have gone and no app-modal
        /// alert or panel is up. A request that has to wait for such a dialog
        /// longer than `Actions.requestLifetime` is dropped instead, and the
        /// user is told.
        case accepted
        /// The request was decided at once and LLMmini stays open: the user
        /// kept working, or the reason is on screen.
        case cancelled
    }

    /// The delegate registered for the quit Apple event.
    static private(set) weak var quitEventReceiver: ApplicationDelegate?

    /// AppKit's own handler for the quit Apple event ends in `terminate`,
    /// which AppKit ignores while a window has a sheet attached: the sender's
    /// request is lost without a trace. That is how "Quit & Reopen" in System
    /// Settings did nothing with Settings open. LLMmini answers the event itself.
    func installOutsideQuitHandler() {
        NSAppleEventManager.shared().setEventHandler(self,
            andSelector: #selector(handleQuitAppleEvent(_:withReplyEvent:)),
            forEventClass: AEEventClass(kCoreEventClass), andEventID: AEEventID(kAEQuitApplication))
        Self.quitEventReceiver = self
    }

    @objc func handleQuitAppleEvent(_ event: NSAppleEventDescriptor, withReplyEvent reply: NSAppleEventDescriptor) {
        if requestQuit(.outside) == .cancelled { Self.markCancelled(reply) }
    }

    /// What AppKit's handler tells the sender when the app stays open.
    fileprivate static func markCancelled(_ reply: NSAppleEventDescriptor) {
        // A sender that wants no reply passes a null descriptor.
        guard reply.descriptorType != DescType(typeNull) else { return }
        reply.setParam(NSAppleEventDescriptor(int32: Int32(userCanceledErr)), forKeyword: AEKeyword(keyErrorNumber))
    }

    /// AppKit may need a moment after a sheet has left before it accepts
    /// `terminate` again. With nothing attached, that many more attempts.
    private static let terminateRetries = 2

    private var quitRequested = false
    private var quitStepScheduled = false
    private var terminatingForRequest = false
    /// How often AppKit has put a terminate to this delegate. `terminate`
    /// returning without this having grown was not put to the delegate.
    private var terminateDecisions = 0
    private var terminatesNotAsked = 0
    private var quitSheetDeadline: ContinuousClock.Instant?
    /// When the latest request was made, and whether it has been waiting for
    /// an app-modal alert or panel; see `Actions.requestLifetime`.
    private var quitRequestedAt: ContinuousClock.Instant?
    private var quitWaitedForDialog = false
    private var heldQuitReplies: [@MainActor (Bool) -> Void] = []

    /// True from a quit request until LLMmini has decided it.
    var quitRequestInProgress: Bool { quitRequested || terminatingForRequest }

    /// Every quit that LLMmini is asked for or asks of itself. AppKit ignores
    /// `terminate` while a sheet is attached, so the order is fixed:
    /// 1. the sheets LLMmini may close are closed through their own state;
    /// 2. it waits, without blocking, until no window has a sheet;
    /// 3. only then it calls `terminate`.
    /// A sheet LLMmini may not close stays as it is. Then `terminate` is not
    /// called at all: the user is told, and whatever that sheet was asking is
    /// never answered here. A restart or an update that asked is dropped.
    @discardableResult
    func requestQuit(_ origin: QuitOrigin) -> QuitRequestAnswer {
        switch terminationState {
        case .pending, .approved:
            // A quit is already being decided. It ends the app or explains itself.
            return .accepted
        case .idle, .draining:
            break
        }
        let alreadyActing = quitRequested || quitStepScheduled || terminatingForRequest
        if !alreadyActing {
            terminatesNotAsked = 0
            quitSheetDeadline = nil
            quitWaitedForDialog = false
        }
        quitRequested = true
        // The latest request counts: its sender is still waiting.
        quitRequestedAt = ContinuousClock.now
        let appModal = actions.isAppModal()
        if appModal { quitWaitedForDialog = true }
        if !alreadyActing, origin != .app, !appModal, actions.attachedSheets() == .nothing {
            // Nothing stands in the way: at once and in the caller's own
            // event, as AppKit's handler and its Quit command do.
            switch terminateForRequest() {
            case .decided, .refused:
                return .cancelled
            case .retrying:
                if origin == .outside, let reply = actions.holdAppleEventReply() { heldQuitReplies.append(reply) }
                return .accepted
            }
        }
        if origin == .outside, let reply = actions.holdAppleEventReply() { heldQuitReplies.append(reply) }
        scheduleQuitStep()
        return .accepted
    }

    private func scheduleQuitStep() {
        guard !quitStepScheduled else { return }
        quitStepScheduled = true
        actions.onRunLoop { [weak self] in self?.continueQuitRequest() }
    }

    private func pauseQuitStep(_ pause: Duration) {
        quitStepScheduled = true
        Task { @MainActor [weak self] in
            try? await Task.sleep(for: pause)
            self?.quitStepScheduled = false
            self?.scheduleQuitStep()
        }
    }

    private func continueQuitRequest() {
        quitStepScheduled = false
        guard quitRequested else {
            // A quit that began meanwhile answered this request too, and the
            // app is still open.
            answerHeldQuitReplies(cancelled: true)
            return
        }
        let appModal = actions.isAppModal()
        guard !appModal, !terminatingForRequest else {
            // An app-modal alert or panel is not fought; the request waits for
            // it. The pause only matters for a modal session that is driven
            // from the default run loop mode.
            if appModal { quitWaitedForDialog = true }
            pauseQuitStep(.milliseconds(250))
            return
        }
        if quitWaitedForDialog {
            // The dialog has closed. The request waited for it for as long as
            // the user took, and a quit must not fire minutes after it was
            // asked, when its sender has given up and nothing would reopen
            // the app.
            quitWaitedForDialog = false
            if let asked = quitRequestedAt, asked.duration(to: .now) > actions.requestLifetime {
                giveUpQuitRequest(QuitRefusal.askedDuringDialog)
                return
            }
        }
        // 1. One layer at a time: a sheet under another closes after it.
        let closing = QuitClosableSheets.shared.closePresented()
        if !closing.isEmpty {
            quitStepScheduled = true
            let deadline = ContinuousClock.now.advanced(by: actions.sheetCloseTimeout)
            Task { @MainActor [weak self] in
                // 2. SwiftUI ends a sheet with an animation.
                while !QuitClosableSheets.areClosed(closing), ContinuousClock.now < deadline {
                    try? await Task.sleep(for: .milliseconds(25))
                }
                guard let self else { return }
                self.quitStepScheduled = false
                self.quitSheetDeadline = nil
                if QuitClosableSheets.areClosed(closing) {
                    // The layer below, or `terminate`; through the run loop,
                    // never from inside this Swift job.
                    self.scheduleQuitStep()
                } else {
                    self.refuseBlockedQuitRequest()
                }
            }
            return
        }
        let attached = actions.attachedSheets()
        guard attached != .nothing else {
            // 3.
            quitSheetDeadline = nil
            _ = terminateForRequest()
            return
        }
        // Nothing more to close, and a sheet is still attached. One LLMmini
        // may close is leaving the screen, or waits under an alert that has
        // just gone. One it may not close gets a short grace as well: it may
        // be the dialog the user has just answered. After that the request is
        // given up; `terminate` is never called into a sheet.
        let patience = attached == .kept ? actions.sheetLeaveGrace : actions.sheetCloseTimeout
        let deadline = quitSheetDeadline ?? ContinuousClock.now.advanced(by: patience)
        quitSheetDeadline = deadline
        if ContinuousClock.now < deadline {
            pauseQuitStep(.milliseconds(50))
        } else {
            refuseBlockedQuitRequest()
        }
    }

    private enum TerminateOutcome {
        /// AppKit put it to the delegate, and the app stays open: the user
        /// kept working, or the quit was turned down with its own notice.
        case decided
        /// AppKit did not put it to the delegate; it is tried again shortly.
        case retrying
        /// AppKit did not put it to the delegate; the user was told.
        case refused
    }

    /// Calls `terminate`, which returns only when the app stays open. Whether
    /// AppKit put it to the delegate is read from `terminateDecisions`, which
    /// every answer of the delegate raises, `terminateLater` included; a quit
    /// asked inside this one cannot lower it.
    private func terminateForRequest() -> TerminateOutcome {
        quitRequested = false
        terminatingForRequest = true
        let decisionsBefore = terminateDecisions
        let replies = heldQuitReplies
        heldQuitReplies.removeAll()
        actions.terminate()
        terminatingForRequest = false
        guard terminateDecisions == decisionsBefore else {
            terminatesNotAsked = 0
            for reply in replies { reply(true) }
            return .decided
        }
        heldQuitReplies = replies + heldQuitReplies
        terminatesNotAsked += 1
        if terminatesNotAsked <= Self.terminateRetries, !actions.isAppModal(), actions.attachedSheets() == .nothing {
            quitRequested = true
            pauseQuitStep(.milliseconds(200))
            return .retrying
        }
        refuseBlockedQuitRequest()
        return .refused
    }

    /// A sheet LLMmini may not close is in the way, or AppKit did not put
    /// `terminate` to the delegate.
    private func refuseBlockedQuitRequest() {
        giveUpQuitRequest(QuitRefusal.blockedByOpenRequest)
    }

    /// The request is not acted on, and the user is told why.
    private func giveUpQuitRequest(_ refusal: (QuitPurpose) -> QuitRefusal) {
        quitRequested = false
        quitRequestedAt = nil
        quitWaitedForDialog = false
        terminatesNotAsked = 0
        quitSheetDeadline = nil
        let purpose = dropPurposeOfQuitRequest()
        // The sender first: it must not wait for the user to read the notice.
        answerHeldQuitReplies(cancelled: true)
        explainLater(refusal(purpose))
    }

    /// What the quit that is being given up was for. A restart or an update
    /// that asked for it is off with it: a later, unrelated Quit must not
    /// relaunch the app or install anything. The staged update is discarded,
    /// so the notice has to say that the update was not installed and has to
    /// be started again; "quit again" would not bring it back.
    private func dropPurposeOfQuitRequest() -> QuitPurpose {
        let purpose: QuitPurpose = pendingHandoff?.purpose ?? (pendingRelaunch != nil ? .restart : .quit)
        pendingRelaunch = nil
        cancelHandoff()
        return purpose
    }

    private func answerHeldQuitReplies(cancelled: Bool) {
        let replies = heldQuitReplies
        heldQuitReplies.removeAll()
        for reply in replies { reply(cancelled) }
    }
}
