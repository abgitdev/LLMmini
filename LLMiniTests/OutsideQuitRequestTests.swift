import AppKit
import SwiftUI
import XCTest
@testable import LLMini

/// SwiftUI controls of an off-screen hosting view, read and pressed through
/// their accessibility objects, as the native composer test already does.
@MainActor
struct QuitTestAXNode {
    let object: NSObject

    private var modern: (any NSAccessibilityProtocol)? { object as? any NSAccessibilityProtocol }

    private func getter(_ name: String) -> Any? {
        let selector = NSSelectorFromString(name)
        return object.responds(to: selector) ? object.perform(selector)?.takeUnretainedValue() : nil
    }

    var identifier: String? { modern?.accessibilityIdentifier() ?? getter("accessibilityIdentifier") as? String }
    var label: String? { modern?.accessibilityLabel() ?? getter("accessibilityLabel") as? String }
    var value: String? { (modern?.accessibilityValue() ?? getter("accessibilityValue")) as? String }
    var children: [Any] { modern?.accessibilityChildren() ?? getter("accessibilityChildren") as? [Any] ?? [] }

    func press() -> Bool {
        if let modern { return modern.accessibilityPerformPress() }
        let selector = NSSelectorFromString("accessibilityPerformPress")
        guard object.responds(to: selector), let method = object.method(for: selector) else { return false }
        typealias Press = @convention(c) (AnyObject, Selector) -> Bool
        return unsafeBitCast(method, to: Press.self)(object, selector)
    }
}

@MainActor
func quitTestAXNodes(in root: NSView) -> [QuitTestAXNode] {
    var pending: [Any] = [root], seen = Set<ObjectIdentifier>(), result: [QuitTestAXNode] = []
    while !pending.isEmpty, result.count < 10_000 {
        guard let object = pending.removeLast() as? NSObject, seen.insert(ObjectIdentifier(object)).inserted else { continue }
        let node = QuitTestAXNode(object: object)
        result.append(node)
        pending += node.children
        if let view = object as? NSView { pending += view.subviews }
    }
    return result
}

/// N29. Every quit request: from another process (macOS's "Quit & Reopen", the
/// Dock, logging out), from the Quit command, and from LLMmini itself (a
/// restart, an update).
///
/// AppKit ignores `terminate` while a sheet is attached, so the order under
/// test is: the sheets LLMmini may close are closed, no sheet is attached any
/// more, and only then `terminate` is called. With a sheet it may not close,
/// `terminate` is not called and the user is told.
///
/// No test host quits and none shows an alert: the delegate's AppKit side is
/// replaced, and its `terminate` enters `decideTermination`, the body of
/// `applicationShouldTerminate`. No Apple event leaves this process. The two
/// tests that call AppKit's real `terminate` swap in an application delegate
/// that answers "cancel", and the one that hands Command-Q to the real menu
/// lets the host's own delegate only count.
@MainActor
final class OutsideQuitRequestTests: XCTestCase {
    private enum Failure: Error { case deadline, modelIOForbidden }

    /// What the quit path asked of AppKit, and what it was answered.
    @MainActor private final class Probe {
        var terminations = 0
        var questions = 0
        var keepsWorking = true
        var decisions: [NSApplication.TerminateReply] = []
        var replies: [Bool] = []
        var explained: [QuitRefusal] = []
        var appModal = false
        /// What the quit path sees when the test has no window of its own.
        var attached = QuitClosableSheets.Attached.nothing
        /// With windows, the real ones are examined, as in the app.
        var windows: [NSWindow] = []
        var runsDeferredAtOnce = false
        var deferred: [@MainActor @Sendable () -> Void] = []
        var holds = 0
        var heldReplies: [Bool] = []
        var beforeDecision: (@MainActor () -> Void)?
        /// What was attached at each call of `terminate`.
        var attachedAtTerminate: [QuitClosableSheets.Attached] = []
        /// "reply" for each sender that was answered and "notice" for each
        /// notice shown, in the order they happened.
        var events: [String] = []

        var attachedNow: QuitClosableSheets.Attached {
            windows.isEmpty ? attached : QuitClosableSheets.shared.attached(in: windows)
        }

        func runDeferred() {
            let work = deferred
            deferred.removeAll()
            for item in work { item() }
        }
    }

    @MainActor private final class Gate {
        private var isOpen = false
        private var waiters: [CheckedContinuation<Void, Never>] = []
        func wait() async {
            guard !isOpen else { return }
            await withCheckedContinuation { waiters.append($0) }
        }
        func open() {
            guard !isOpen else { return }
            isOpen = true
            let pending = waiters
            waiters.removeAll()
            for waiter in pending { waiter.resume() }
        }
    }

    private var savedWorkInProgress: (@MainActor () -> Bool)?
    private var savedReceiver: ApplicationDelegate?
    /// Kept until the host's own delegate is registered again.
    private var testReceiver: ApplicationDelegate?

    override func setUp() async throws {
        try await super.setUp()
        savedWorkInProgress = ApplicationDelegate.workInProgress
        savedReceiver = ApplicationDelegate.quitEventReceiver
        ApplicationDelegate.workInProgress = nil
    }

    override func tearDown() async throws {
        ApplicationDelegate.workInProgress = savedWorkInProgress
        // A test delegate must not stay registered for the host's quit event.
        if testReceiver != nil {
            if let savedReceiver {
                savedReceiver.installOutsideQuitHandler()
            } else {
                NSAppleEventManager.shared().removeEventHandler(
                    forEventClass: AEEventClass(kCoreEventClass), andEventID: AEEventID(kAEQuitApplication))
            }
            testReceiver = nil
        }
        savedReceiver = nil
        try await super.tearDown()
    }

    private func makeDelegate(_ probe: Probe,
                              processes: TerminalBackgroundProcesses = TerminalBackgroundProcesses()) -> ApplicationDelegate {
        let delegate = ApplicationDelegate(terminationReplyTimeout: .seconds(10), backgroundProcesses: processes)
        delegate.actions = ApplicationDelegate.Actions(
            terminate: { [weak delegate] in
                probe.terminations += 1
                probe.attachedAtTerminate.append(probe.attachedNow)
                probe.beforeDecision?()
                guard let delegate else { return }
                probe.decisions.append(delegate.decideTermination {
                    probe.replies.append($0)
                    probe.events.append("reply")
                })
            },
            confirmStoppingWork: {
                probe.questions += 1
                return !probe.keepsWorking
            },
            explain: {
                probe.explained.append($0)
                probe.events.append("notice")
            },
            isAppModal: { probe.appModal },
            attachedSheets: { probe.attachedNow },
            onRunLoop: { work in
                if probe.runsDeferredAtOnce { work() } else { probe.deferred.append(work) }
            },
            holdAppleEventReply: {
                probe.holds += 1
                return {
                    probe.heldReplies.append($0)
                    probe.events.append("reply")
                }
            },
            sheetCloseTimeout: .seconds(5),
            sheetLeaveGrace: .milliseconds(150))
        return delegate
    }

    private func until(_ what: String, _ predicate: @MainActor () -> Bool) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(8))
        while !predicate() {
            guard ContinuousClock.now < deadline else {
                XCTFail("Timed out waiting for " + what)
                throw Failure.deadline
            }
            try await Task.sleep(for: .milliseconds(20))
        }
    }

    private func offscreenWindow(_ view: some View, size: NSSize) -> NSWindow {
        let window = NSWindow(contentRect: .init(origin: .zero, size: size),
            styleMask: [.titled, .resizable], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = NSHostingView(rootView: view)
        window.setFrameOrigin(.init(x: (NSScreen.screens.map { $0.frame.maxX }.max() ?? 2000) + 100, y: 100))
        if !NSRunningApplication.current.isFinishedLaunching { NSApp.finishLaunching() }
        window.orderFrontRegardless()
        return window
    }

    private func close(_ window: NSWindow) {
        for sheet in window.sheets {
            for nested in sheet.sheets { sheet.endSheet(nested); nested.orderOut(nil) }
            window.endSheet(sheet)
            sheet.orderOut(nil)
        }
        window.orderOut(nil)
        window.contentView = nil
        window.close()
    }

    /// A window with an AppKit sheet nobody registered: not one LLMmini may close.
    private func windowWithUnregisteredSheet() async throws -> (window: NSWindow, sheet: NSWindow) {
        let window = offscreenWindow(Color.clear.frame(width: 400, height: 300), size: .init(width: 400, height: 300))
        let sheet = NSWindow(contentRect: .init(x: 0, y: 0, width: 200, height: 120),
            styleMask: [.titled], backing: .buffered, defer: false)
        sheet.isReleasedWhenClosed = false
        // With the handler this is AppKit's plain call, not its async form.
        window.beginSheet(sheet) { _ in }
        try await until("the sheet") { window.attachedSheet === sheet }
        return (window, sheet)
    }

    // MARK: - The platform fact

    /// What the whole order rests on, found on 19 November with a standalone
    /// AppKit probe: while a window has a sheet attached, AppKit does not put
    /// `terminate` to the delegate. Nothing is reported and the app keeps
    /// running. Should AppKit ever start asking, this fails and says so.
    ///
    /// The second half is the other side of the same fact, measured with
    /// LLMmini's own criterion: once `QuitClosableSheets` reports no sheet,
    /// `terminate` is put to the delegate. That is the moment the quit path
    /// calls it.
    ///
    /// This test and `testAfterTheQuitPathClosesSettingsAppKitPutsTheFirstTerminateToTheDelegate`
    /// are the only ones that call AppKit's real `terminate`. The application
    /// delegate is replaced by one that answers "cancel", and the host's own
    /// delegate is set to keep working as well, so the host cannot quit
    /// either way.
    func testPlatformFactAppKitDoesNotPutTerminateToTheDelegateWhileASheetIsAttached() async throws {
        @MainActor final class Recorder: NSObject, NSApplicationDelegate {
            var asked = 0
            func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
                asked += 1
                return .terminateCancel
            }
        }
        guard NSApp.modalWindow == nil else { throw XCTSkip("An app-modal window is up in the test host") }
        let (window, sheet) = try await windowWithUnregisteredSheet()
        defer { close(window) }

        let host = savedReceiver
        let hostActions = host?.actions
        host?.actions.confirmStoppingWork = { false }
        host?.actions.explain = { _ in }
        ApplicationDelegate.workInProgress = { true }
        let recorder = Recorder()
        let applicationDelegate = NSApp.delegate
        NSApp.delegate = recorder
        defer {
            NSApp.delegate = applicationDelegate
            if let host, let hostActions { host.actions = hostActions }
        }
        guard NSApp.delegate === recorder else {
            throw XCTSkip("The test host does not accept another application delegate")
        }

        NSApp.terminate(nil)
        XCTAssertEqual(recorder.asked, 0,
            "AppKit now puts terminate to the delegate with a sheet attached; the quit path no longer has to close sheets first")

        window.endSheet(sheet)
        sheet.orderOut(nil)
        try await until("the sheet to leave") { QuitClosableSheets.shared.attached(in: [window]) == .nothing }
        guard QuitClosableSheets.shared.attached(in: NSApp.windows) == .nothing else {
            throw XCTSkip("Another window of the test host still shows a sheet; the second half needs none")
        }
        NSApp.terminate(nil)
        XCTAssertEqual(recorder.asked, 1,
            "With no sheet by LLMmini's own criterion, AppKit must put terminate to the delegate")
        withExtendedLifetime(recorder) {}
    }

    /// What "the user is told" rests on when a sheet is kept: the notice is a
    /// critical alert, and AppKit shows a critical alert at once, above the
    /// sheet that is already attached. Should it start to wait behind that
    /// sheet, the user would learn nothing until they had closed it, and this
    /// fails.
    ///
    /// The alert is presented and registered as `QuitAlerts.explain` does it.
    /// The next quit request then closes the notice and nothing else: the
    /// sheet below is not LLMmini's to close and stays attached.
    func testPlatformFactACriticalAlertIsShownAboveASheetThatIsAlreadyAttached() async throws {
        @MainActor final class Ended { var value = false }
        let (window, sheet) = try await windowWithUnregisteredSheet()
        defer { close(window) }

        let alert = NSAlert()
        alert.alertStyle = .critical
        alert.messageText = "N29"
        let ended = Ended()
        let notice = alert.window
        let registration = QuitClosableSheets.shared.register(window: notice) { [weak window] in
            if notice.sheetParent != nil { window?.endSheet(notice) }
        }
        defer { QuitClosableSheets.shared.unregister(registration) }
        alert.beginSheetModal(for: window) { _ in ended.value = true }
        try await until("the critical alert to be shown") { notice.isVisible && notice.sheetParent != nil }
        XCTAssertFalse(ended.value)
        XCTAssertTrue(sheet.sheetParent === window, "The sheet below stays attached")
        XCTAssertEqual(QuitClosableSheets.shared.attached(in: [window]), .kept)

        let closing = QuitClosableSheets.shared.closePresented()
        XCTAssertEqual(closing.count, 1, "The notice is closed, and only the notice")
        try await until("the notice to leave") { ended.value && QuitClosableSheets.areClosed(closing) }
        XCTAssertFalse(notice.isVisible)
        XCTAssertTrue(window.attachedSheet === sheet, "The sheet below is the window's sheet again")
        XCTAssertTrue(sheet.isVisible)
        XCTAssertEqual(QuitClosableSheets.shared.attached(in: [window]), .kept)
    }

    // MARK: - The quit Apple event

    private func quitAppleEvent() -> (event: NSAppleEventDescriptor, reply: NSAppleEventDescriptor) {
        let own = NSAppleEventDescriptor.currentProcess()
        let event = NSAppleEventDescriptor(eventClass: AEEventClass(kCoreEventClass),
            eventID: AEEventID(kAEQuitApplication), targetDescriptor: own,
            returnID: AEReturnID(kAutoGenerateReturnID), transactionID: AETransactionID(kAnyTransactionID))
        let reply = NSAppleEventDescriptor(eventClass: AEEventClass(kCoreEventClass),
            eventID: AEEventID(kAEAnswer), targetDescriptor: own,
            returnID: AEReturnID(kAutoGenerateReturnID), transactionID: AETransactionID(kAnyTransactionID))
        return (event, reply)
    }

    /// The event goes through the Apple event manager's handler table, where
    /// AppKit delivers the one another process sends: LLMmini's handler is the
    /// one registered for it.
    func testQuitAppleEventReachesTheQuitDecisionThroughTheAppleEventManager() {
        let probe = Probe()
        let delegate = makeDelegate(probe)
        testReceiver = delegate
        delegate.installOutsideQuitHandler()
        XCTAssertTrue(ApplicationDelegate.quitEventReceiver === delegate)

        let (event, reply) = quitAppleEvent()
        var handlerContext = 0
        let status = withUnsafeMutablePointer(to: &handlerContext) { context in
            NSAppleEventManager.shared().dispatchRawAppleEvent(event.aeDesc!,
                withRawReply: UnsafeMutablePointer(mutating: reply.aeDesc!),
                handlerRefCon: UnsafeMutableRawPointer(context))
        }

        XCTAssertEqual(Int(status), Int(noErr))
        XCTAssertEqual(probe.terminations, 1, "With nothing in the way the request is decided at once")
        XCTAssertEqual(probe.decisions, [.terminateNow])
        XCTAssertEqual(probe.holds, 0)
        XCTAssertTrue(probe.explained.isEmpty)
        XCTAssertFalse(delegate.quitRequestInProgress)
    }

    /// The sender learns what AppKit's own handler would have told it: the app
    /// stayed open because the user chose to.
    func testQuitAppleEventIsAnsweredCancelledWhenTheUserKeepsWorking() {
        ApplicationDelegate.workInProgress = { true }
        let probe = Probe()
        let delegate = makeDelegate(probe)
        let (event, reply) = quitAppleEvent()

        delegate.handleQuitAppleEvent(event, withReplyEvent: reply)

        XCTAssertEqual(probe.terminations, 1)
        XCTAssertEqual(probe.questions, 1)
        XCTAssertEqual(probe.decisions, [.terminateCancel])
        XCTAssertTrue(probe.replies.isEmpty)
        XCTAssertEqual(reply.paramDescriptor(forKeyword: AEKeyword(keyErrorNumber))?.int32Value, Int32(userCanceledErr))
        XCTAssertTrue(probe.explained.isEmpty, "Keep Working is the user's own answer and needs no notice")
    }

    /// The lost request of 19 November, with a sheet LLMmini may not close:
    /// `terminate` is not called into the sheet, the sheet stays as it is, and
    /// the request does not vanish. The user is told and the sender hears
    /// "cancelled".
    func testQuitAppleEventWithASheetLLMminiMayNotCloseIsExplainedNotLost() async throws {
        let (window, sheet) = try await windowWithUnregisteredSheet()
        defer { close(window) }
        let probe = Probe()
        probe.runsDeferredAtOnce = true
        probe.windows = [window]
        let delegate = makeDelegate(probe)
        XCTAssertEqual(probe.attachedNow, .kept)
        let (event, reply) = quitAppleEvent()

        delegate.handleQuitAppleEvent(event, withReplyEvent: reply)
        XCTAssertEqual(probe.holds, 1, "The answer to the sender waits for the outcome")
        try await until("the explanation") { !probe.explained.isEmpty }

        XCTAssertEqual(probe.explained, [.blockedByOpenRequest(.quit)])
        XCTAssertEqual(probe.explained.first?.titleKey, "LLMmini was asked to quit")
        XCTAssertEqual(probe.explained.first?.messageKey,
                       "Answer or close the open request first, then quit LLMmini again.")
        XCTAssertEqual(probe.terminations, 0, "terminate is never called with a sheet attached")
        XCTAssertEqual(probe.heldReplies, [true])
        XCTAssertTrue(window.attachedSheet === sheet, "The sheet stays as it is")
        XCTAssertFalse(delegate.quitRequestInProgress)
    }

    func testRequestWhileAQuitIsAlreadyBeingDecidedJoinsIt() async throws {
        let probe = Probe()
        let delegate = makeDelegate(probe)
        let started = Gate(), release = Gate()
        delegate.install {
            started.open()
            await release.wait()
            return true
        }
        XCTAssertEqual(delegate.decideTermination { probe.replies.append($0) }, .terminateLater)
        await started.wait()

        XCTAssertEqual(delegate.requestQuit(.outside), .accepted)
        XCTAssertEqual(delegate.requestQuit(.menu), .accepted)
        XCTAssertEqual(delegate.requestQuit(.app), .accepted)
        XCTAssertEqual(probe.terminations, 0, "The quit under way answers the request")
        XCTAssertEqual(probe.holds, 0)
        XCTAssertTrue(probe.deferred.isEmpty)
        XCTAssertFalse(delegate.quitRequestInProgress)

        release.open()
        try await until("the reply") { probe.replies == [true] }
        XCTAssertTrue(probe.explained.isEmpty)
    }

    // MARK: - Where terminate is called from

    func testQuitCommandWithNothingInTheWayIsDecidedAtOnce() {
        ApplicationDelegate.workInProgress = { true }
        let probe = Probe()
        let delegate = makeDelegate(probe)

        XCTAssertEqual(delegate.requestQuit(.menu), .cancelled)

        XCTAssertEqual(probe.terminations, 1)
        XCTAssertEqual(probe.decisions, [.terminateCancel])
        XCTAssertTrue(probe.deferred.isEmpty)
        XCTAssertEqual(probe.holds, 0)
    }

    /// A restart or an update asks from a button action or an async job.
    /// AppKit runs a nested event loop for `terminateLater`, so `terminate`
    /// starts from the run loop, never inside the caller.
    func testQuitAskedByLLMminiItselfStartsFromTheRunLoop() {
        let probe = Probe()
        let delegate = makeDelegate(probe)

        XCTAssertEqual(delegate.requestQuit(.app), .accepted)
        XCTAssertEqual(probe.terminations, 0)
        XCTAssertEqual(probe.deferred.count, 1)
        XCTAssertTrue(delegate.quitRequestInProgress)

        probe.runDeferred()
        XCTAssertEqual(probe.terminations, 1)
        XCTAssertEqual(probe.decisions, [.terminateNow])
        XCTAssertFalse(delegate.quitRequestInProgress)
    }

    // MARK: - terminate that AppKit does not put to the delegate

    /// The last line of defence. With nothing LLMmini can see in the way, it
    /// tries twice more, then tells the user instead of leaving the request
    /// lost without a word.
    func testTerminateThatAppKitDoesNotPutToTheDelegateIsRetriedThenExplained() async throws {
        let probe = Probe()
        probe.runsDeferredAtOnce = true
        let delegate = makeDelegate(probe)
        delegate.actions.terminate = { probe.terminations += 1 }

        XCTAssertEqual(delegate.requestQuit(.outside), .accepted)
        XCTAssertEqual(probe.terminations, 1)
        XCTAssertEqual(probe.holds, 1, "The sender is answered when the outcome is known")
        XCTAssertTrue(probe.explained.isEmpty)
        try await until("the explanation") { !probe.explained.isEmpty }

        XCTAssertEqual(probe.terminations, 3)
        XCTAssertEqual(probe.explained, [.blockedByOpenRequest(.quit)])
        XCTAssertEqual(probe.heldReplies, [true])
        XCTAssertFalse(delegate.quitRequestInProgress)
    }

    func testTerminateThatIsPutToTheDelegateOnTheSecondAttemptNeedsNoNotice() async throws {
        let probe = Probe()
        probe.runsDeferredAtOnce = true
        let delegate = makeDelegate(probe)
        let decide = delegate.actions.terminate
        var calls = 0
        delegate.actions.terminate = {
            calls += 1
            if calls > 1 { decide() }
        }

        XCTAssertEqual(delegate.requestQuit(.menu), .accepted)
        try await until("the second attempt") { calls == 2 }

        XCTAssertEqual(probe.terminations, 1, "The delegate was asked once")
        XCTAssertEqual(probe.decisions, [.terminateNow])
        try await Task.sleep(for: .milliseconds(500))
        XCTAssertEqual(calls, 2)
        XCTAssertTrue(probe.explained.isEmpty)
    }

    /// `terminateLater` is an answer. A quit that is being decided must never
    /// be taken for one AppKit did not put to the delegate.
    func testTerminateLaterIsNeverTakenForNotAsked() async throws {
        let probe = Probe()
        probe.runsDeferredAtOnce = true
        let delegate = makeDelegate(probe)
        let started = Gate(), release = Gate()
        delegate.install {
            started.open()
            await release.wait()
            return true
        }

        _ = delegate.requestQuit(.menu)
        XCTAssertEqual(probe.decisions, [.terminateLater])
        await started.wait()
        try await Task.sleep(for: .milliseconds(500))

        XCTAssertEqual(probe.terminations, 1, "No second attempt")
        XCTAssertTrue(probe.explained.isEmpty)
        release.open()
        try await until("the reply") { probe.replies == [true] }
        XCTAssertTrue(probe.explained.isEmpty)
    }

    // MARK: - App-modal alerts and panels

    func testRequestDuringAnAppModalPanelWaitsAndIsActedOnWhenItCloses() {
        ApplicationDelegate.workInProgress = { true }
        let probe = Probe()
        let delegate = makeDelegate(probe)
        probe.appModal = true

        XCTAssertEqual(delegate.requestQuit(.outside), .accepted)
        XCTAssertEqual(delegate.requestQuit(.outside), .accepted)
        XCTAssertEqual(probe.terminations, 0, "An app-modal panel is not fought")
        XCTAssertEqual(probe.deferred.count, 1, "Requests that wait together are acted on together")
        XCTAssertEqual(probe.holds, 2)
        XCTAssertTrue(delegate.quitRequestInProgress)

        probe.appModal = false
        probe.runDeferred()

        XCTAssertEqual(probe.terminations, 1)
        XCTAssertEqual(probe.questions, 1)
        XCTAssertEqual(probe.decisions, [.terminateCancel])
        XCTAssertEqual(probe.heldReplies, [true, true], "Both senders are told the user kept working")
        XCTAssertFalse(delegate.quitRequestInProgress)
        XCTAssertTrue(probe.deferred.isEmpty)
    }

    /// The user quits, LLMmini asks about the working model, and meanwhile
    /// another process asks to quit as well. "Keep Working" answers that
    /// second request too: its sender hears "cancelled", the question does not
    /// come back, and LLMmini does not quit later.
    func testKeepWorkingAlsoAnswersARequestThatArrivedWhileTheQuestionWasOpen() async throws {
        ApplicationDelegate.workInProgress = { true }
        let probe = Probe()
        let delegate = makeDelegate(probe)
        delegate.actions.confirmStoppingWork = { [weak delegate] in
            probe.questions += 1
            if probe.questions == 1 {
                probe.appModal = true
                XCTAssertEqual(delegate?.requestQuit(.outside), .accepted)
                probe.appModal = false
            }
            return false
        }

        XCTAssertEqual(delegate.requestQuit(.menu), .cancelled)
        XCTAssertEqual(probe.terminations, 1)
        XCTAssertEqual(probe.questions, 1)
        XCTAssertFalse(delegate.quitRequestInProgress, "Keep Working left no request pending")
        XCTAssertEqual(probe.deferred.count, 1, "Only the sender of the second request is still owed its answer")

        probe.runDeferred()

        XCTAssertEqual(probe.heldReplies, [true], "It hears that the user kept working")
        XCTAssertEqual(probe.terminations, 1, "No second attempt")
        XCTAssertEqual(probe.questions, 1, "The question is not asked again")
        XCTAssertEqual(probe.decisions, [.terminateCancel])
        XCTAssertFalse(delegate.quitRequestInProgress)
        XCTAssertTrue(probe.explained.isEmpty)

        try await Task.sleep(for: .milliseconds(400))
        probe.runDeferred()
        XCTAssertEqual(probe.terminations, 1, "And LLMmini does not quit later")
        XCTAssertEqual(probe.questions, 1)
        XCTAssertTrue(probe.deferred.isEmpty)
    }

    /// A request that arrives while an app-modal panel is up waits for it. The
    /// user may leave an Open panel open for minutes; by then the sender has
    /// given up and nothing would reopen the app. A request older than its
    /// lifetime when the panel closes is dropped, and the user is told.
    func testRequestThatWaitedTooLongForADialogIsDroppedAndTheUserIsTold() async throws {
        ApplicationDelegate.workInProgress = { true }
        let probe = Probe()
        let delegate = makeDelegate(probe)
        delegate.actions.requestLifetime = .milliseconds(120)
        probe.appModal = true

        XCTAssertEqual(delegate.requestQuit(.outside), .accepted)
        XCTAssertEqual(probe.holds, 1)
        XCTAssertEqual(probe.deferred.count, 1)
        try await Task.sleep(for: .milliseconds(300))
        probe.appModal = false
        probe.runDeferred()

        XCTAssertEqual(probe.terminations, 0, "The quit does not fire long after it was asked")
        XCTAssertEqual(probe.questions, 0)
        XCTAssertEqual(probe.heldReplies, [true], "The sender is answered \"cancelled\"")
        XCTAssertFalse(delegate.quitRequestInProgress)
        XCTAssertTrue(probe.explained.isEmpty, "The notice starts from the run loop")
        probe.runDeferred()
        XCTAssertEqual(probe.explained, [.askedDuringDialog(.quit)])
        XCTAssertEqual(probe.explained.first?.titleKey, "LLMmini did not quit")
        XCTAssertEqual(probe.explained.first?.messageKey,
                       "It was asked to quit while a dialog was open. Quit LLMmini again if you still want to.")
        XCTAssertEqual(probe.events, ["reply", "notice"])

        try await Task.sleep(for: .milliseconds(400))
        probe.runDeferred()
        XCTAssertEqual(probe.terminations, 0, "Nor later")
        XCTAssertTrue(probe.deferred.isEmpty)
    }

    /// The latest request counts. A sender that asked a moment before the
    /// panel closed is still waiting, however long an earlier one has waited.
    func testLaterRequestKeepsTheWaitingRequestGood() async throws {
        let probe = Probe()
        let delegate = makeDelegate(probe)
        delegate.actions.requestLifetime = .milliseconds(250)
        probe.appModal = true

        XCTAssertEqual(delegate.requestQuit(.outside), .accepted)
        try await Task.sleep(for: .milliseconds(400))
        XCTAssertEqual(delegate.requestQuit(.outside), .accepted)
        probe.appModal = false
        probe.runDeferred()

        XCTAssertEqual(probe.terminations, 1, "It is acted on when the panel closes")
        XCTAssertEqual(probe.decisions, [.terminateNow])
        XCTAssertEqual(probe.heldReplies.count, 2)
        XCTAssertTrue(probe.explained.isEmpty)
        probe.runDeferred()
        XCTAssertTrue(probe.explained.isEmpty)
    }

    /// LLMmini's own restart and update are dropped the same way, and named:
    /// after a restart or an update that did not start, quitting again would
    /// bring neither back.
    func testRestartAndUpdateThatWaitedTooLongForADialogAreDroppedAndNamed() async throws {
        for purpose in [QuitPurpose.restart, .update] {
            let probe = Probe()
            probe.runsDeferredAtOnce = true
            let delegate = makeDelegate(probe)
            delegate.actions.requestLifetime = .milliseconds(120)
            delegate.install { true }
            var launches = 0, handOffs = 0, cancelledHandOffs = 0
            probe.appModal = true

            if purpose == .restart {
                AppLanguagePolicy.relaunch(using: delegate, launch: { launches += 1 })
            } else {
                try delegate.requestTerminationHandoff(launch: { handOffs += 1 }, cancelled: { cancelledHandOffs += 1 })
                XCTAssertEqual(delegate.requestQuit(.app), .accepted)
            }
            try await Task.sleep(for: .milliseconds(300))
            XCTAssertTrue(probe.explained.isEmpty)
            probe.appModal = false
            try await until("the notice") { !probe.explained.isEmpty || probe.terminations > 0 }

            XCTAssertEqual(probe.explained, [.askedDuringDialog(purpose)])
            XCTAssertEqual(probe.terminations, 0)
            XCTAssertEqual(cancelledHandOffs, purpose == .update ? 1 : 0)

            // Neither happens at a later, unrelated Quit.
            _ = delegate.requestQuit(.menu)
            XCTAssertEqual(probe.decisions, [.terminateLater])
            try await until("the reply") { probe.replies == [true] }
            delegate.applicationWillTerminate(Notification(name: NSApplication.willTerminateNotification))
            XCTAssertEqual(launches, 0)
            XCTAssertEqual(handOffs, 0)
        }
    }

    /// The same, but the user chooses "Stop and Quit": that quit answers the
    /// outside request too, and no second one starts.
    func testRequestThatArrivesWhileTheQuestionIsOpenIsServedByStopAndQuit() async throws {
        ApplicationDelegate.workInProgress = { true }
        let probe = Probe()
        let delegate = makeDelegate(probe)
        delegate.install { true }
        delegate.actions.confirmStoppingWork = { [weak delegate] in
            probe.questions += 1
            probe.appModal = true
            XCTAssertEqual(delegate?.requestQuit(.outside), .accepted)
            probe.appModal = false
            return true
        }

        _ = delegate.requestQuit(.menu)
        XCTAssertEqual(probe.decisions, [.terminateLater])
        XCTAssertFalse(delegate.quitRequestInProgress)
        try await until("the reply") { probe.replies == [true] }

        probe.runDeferred()

        XCTAssertEqual(probe.terminations, 1, "The quit the user confirmed served the request")
        XCTAssertEqual(probe.questions, 1)
        XCTAssertEqual(probe.heldReplies.count, 1, "No Apple event stays suspended")
    }

    // MARK: - The sender is answered before the notice

    /// A notice may be an app-modal alert that returns only when the user has
    /// clicked OK. So the sender of the request is answered first, and the
    /// notice starts from the run loop, not where the request is given up.
    func testSenderIsAnsweredBeforeTheNoticeAndTheNoticeStartsFromTheRunLoop() async throws {
        let probe = Probe()
        probe.attached = .kept
        let delegate = makeDelegate(probe)

        XCTAssertEqual(delegate.requestQuit(.outside), .accepted)
        XCTAssertEqual(probe.holds, 1)
        // The steps of the request, run by hand until the grace for the kept
        // sheet is over and the request is given up.
        try await until("the answer to the sender") {
            if probe.heldReplies.isEmpty { probe.runDeferred() }
            return !probe.heldReplies.isEmpty
        }

        XCTAssertEqual(probe.heldReplies, [true], "The sender hears \"cancelled\"")
        XCTAssertTrue(probe.explained.isEmpty, "Nothing is shown where the request is given up")
        XCTAssertEqual(probe.deferred.count, 1, "The notice waits for the run loop")
        XCTAssertFalse(delegate.quitRequestInProgress)

        probe.runDeferred()
        XCTAssertEqual(probe.explained, [.blockedByOpenRequest(.quit)])
        XCTAssertEqual(probe.events, ["reply", "notice"])
        XCTAssertEqual(probe.terminations, 0)
    }

    /// A sheet LLMmini asked to close stays on screen past its time. The
    /// request is given up inside the job that waited for it; that job answers
    /// the sender and shows nothing itself, or an app-modal notice would hold
    /// the main actor for as long as it is up.
    func testSheetThatDoesNotCloseInTimeIsGivenUpWithTheSenderAnsweredFirst() async throws {
        let (window, sheet) = try await windowWithUnregisteredSheet()
        defer { close(window) }
        var asked = 0
        let registration = QuitClosableSheets.shared.register(window: sheet) { asked += 1 }
        defer { QuitClosableSheets.shared.unregister(registration) }
        let probe = Probe()
        probe.windows = [window]
        let delegate = makeDelegate(probe)
        delegate.actions.sheetCloseTimeout = .milliseconds(200)
        XCTAssertEqual(probe.attachedNow, .closable)

        XCTAssertEqual(delegate.requestQuit(.outside), .accepted)
        probe.runDeferred()
        XCTAssertEqual(asked, 1, "The sheet was asked to close")
        try await until("the answer to the sender") { !probe.heldReplies.isEmpty }

        XCTAssertEqual(probe.heldReplies, [true])
        XCTAssertTrue(probe.explained.isEmpty, "The job that gave the request up shows nothing itself")
        XCTAssertEqual(probe.deferred.count, 1, "The notice waits for the run loop")
        probe.runDeferred()
        XCTAssertEqual(probe.explained, [.blockedByOpenRequest(.quit)])
        XCTAssertEqual(probe.events, ["reply", "notice"])
        XCTAssertEqual(probe.terminations, 0, "terminate is never called into a sheet")
        XCTAssertTrue(window.attachedSheet === sheet)
        XCTAssertFalse(delegate.quitRequestInProgress)
    }

    // MARK: - Sheets LLMmini may close

    // Not private: the macro's conformance extension has to reach the type.
    @MainActor @Observable final class SheetState {
        var showsSettings = false
        var showsOuter = false
        var showsInner = false
        /// Whether LLMmini may close the sheet right now.
        var outerIsSafe = true
        var innerIsSafe = true
        var closed: [String] = []
    }

    private struct SettingsHost: View {
        @Bindable var state: SheetState
        let section: SettingsView.Section
        let permissions: MacOSPermissions
        let relaunch: @MainActor () -> Void
        var body: some View {
            Button { state.showsSettings = true } label: { Text(verbatim: "Open Settings") }
                .accessibilityIdentifier("host.openSettings")
                .frame(width: 900, height: 760)
                .sheet(isPresented: $state.showsSettings) {
                    SettingsView(initialSection: section, permissions: permissions, relaunch: relaunch)
                }
        }
    }

    /// The real Settings view as a sheet of a real window, with fixture
    /// libraries, no model, and permissions that never reach macOS.
    private func withSettingsSheet(
        section: SettingsView.Section = .privacy,
        permissions: MacOSPermissions? = nil,
        relaunch: @escaping @MainActor () -> Void = { XCTFail("No restart was asked for") },
        _ body: (NSWindow, SheetState) async throws -> Void
    ) async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("QuitSettings-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let runtime = RuntimeCoordinator(engine: LLMEngine(
            packageProbe: { _ in throw Failure.modelIOForbidden },
            modelLoader: { _ in throw Failure.modelIOForbidden }), runSupervisor: RunSupervisor())
        let state = SheetState()
        let window = offscreenWindow(SettingsHost(state: state, section: section,
                permissions: permissions ?? MacOSPermissions(client: MacOSPermissionSpy()), relaunch: relaunch)
            .environment(ModelLibrary(rootPaths: [], persistRootPaths: false))
            .environment(runtime)
            .environment(AppSkillLibrary(rootURL: root.appendingPathComponent("skills")))
            .environment(AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas"),
                                           mutationAllowed: { false })),
            size: .init(width: 900, height: 760))
        NSApp.accessibilitySetValue(true, forAttribute: .init(rawValue: "AXManualAccessibility"))
        NSApp.accessibilitySetValue(true, forAttribute: .init(rawValue: "AXEnhancedUserInterface"))
        defer {
            NSApp.accessibilitySetValue(false, forAttribute: .init(rawValue: "AXManualAccessibility"))
            NSApp.accessibilitySetValue(false, forAttribute: .init(rawValue: "AXEnhancedUserInterface"))
            state.showsSettings = false
            close(window)
            try? FileManager.default.removeItem(at: root)
        }
        try await Task.sleep(for: .milliseconds(150))
        state.showsSettings = true
        try await until("Settings to open") { window.attachedSheet != nil && QuitClosableSheets.shared.hasPresentedSheet }
        try await body(window, state)
    }

    /// Cover an OS quit request with Settings open.
    func testSettingsIsClosedThenNoSheetIsAttachedThenTerminateIsCalledOnce() async throws {
        try await withSettingsSheet { window, state in
            let probe = Probe()
            probe.runsDeferredAtOnce = true
            probe.windows = [window]
            let delegate = makeDelegate(probe)
            var settingsShownAtDecision: Bool?
            probe.beforeDecision = { settingsShownAtDecision = state.showsSettings || window.attachedSheet != nil }
            XCTAssertEqual(probe.attachedNow, .closable)

            XCTAssertEqual(delegate.requestQuit(.outside), .accepted)
            XCTAssertEqual(probe.terminations, 0, "terminate is not called while Settings is attached")
            XCTAssertEqual(probe.holds, 1)
            XCTAssertTrue(delegate.quitRequestInProgress)

            try await until("the quit decision") { probe.terminations == 1 }
            XCTAssertEqual(probe.attachedAtTerminate, [.nothing], "terminate is called with no sheet attached")
            XCTAssertEqual(settingsShownAtDecision, false)
            XCTAssertFalse(state.showsSettings, "Closed through the state that presents it, not behind SwiftUI's back")
            XCTAssertNil(window.attachedSheet)
            XCTAssertEqual(probe.decisions, [.terminateNow])
            XCTAssertFalse(delegate.quitRequestInProgress)

            try await Task.sleep(for: .milliseconds(400))
            XCTAssertEqual(probe.terminations, 1, "Called once")
            XCTAssertTrue(probe.explained.isEmpty)
        }
    }

    /// Settings is attached but not visible, and a quit request arrives: it is
    /// closed through its state and `terminate` is called once, with nothing
    /// attached, exactly as when it is on screen.
    private func assertSettingsThatIsNotVisibleIsClosedThenTerminateIsCalledOnce(
        _ window: NSWindow, _ state: SheetState, line: UInt = #line
    ) async throws {
        let sheet = try XCTUnwrap(window.attachedSheet, "The sheet stays attached", line: line)
        XCTAssertFalse(sheet.isVisible, "Attached, but not visible", line: line)
        let probe = Probe()
        probe.runsDeferredAtOnce = true
        probe.windows = [window]
        let delegate = makeDelegate(probe)
        XCTAssertEqual(probe.attachedNow, .closable, line: line)

        XCTAssertEqual(delegate.requestQuit(.outside), .accepted, line: line)
        XCTAssertEqual(probe.terminations, 0, line: line)
        try await until("the quit decision") { probe.terminations == 1 || !probe.explained.isEmpty }

        XCTAssertTrue(probe.explained.isEmpty, "The quit is not turned down", line: line)
        XCTAssertEqual(probe.terminations, 1, line: line)
        XCTAssertEqual(probe.attachedAtTerminate, [.nothing], line: line)
        XCTAssertEqual(probe.decisions, [.terminateNow], line: line)
        XCTAssertFalse(state.showsSettings, "Closed through the state that presents it", line: line)
        XCTAssertNil(window.attachedSheet, line: line)
        XCTAssertFalse(delegate.quitRequestInProgress, line: line)
    }

    /// Cover a quit request with the window minimized to the Dock.
    /// `terminate` for a sheet on a minimized window as for any other, so the
    /// quit path closes it there too. It used to wait for a sheet nobody could
    /// see, and then turned the quit down.
    func testSettingsOnAMinimizedWindowIsClosedThenTerminateIsCalledOnce() async throws {
        try await withSettingsSheet { window, state in
            window.styleMask.insert(.miniaturizable)
            window.miniaturize(nil)
            defer { window.deminiaturize(nil) }
            try await until("the window to be in the Dock") { window.isMiniaturized && !window.isVisible }
            try await assertSettingsThatIsNotVisibleIsClosedThenTerminateIsCalledOnce(window, state)
        }
    }

    /// Cover a quit request while the app is hidden.
    /// pressed in System Settings while LLMmini is out of sight.
    func testSettingsInAHiddenAppIsClosedThenTerminateIsCalledOnce() async throws {
        guard !NSApp.isHidden else { throw XCTSkip("The test host is hidden already") }
        try await withSettingsSheet { window, state in
            NSApp.hide(nil)
            defer { NSApp.unhideWithoutActivation() }
            try await until("the app to be hidden") { NSApp.isHidden && !window.isVisible }
            try await assertSettingsThatIsNotVisibleIsClosedThenTerminateIsCalledOnce(window, state)
        }
    }

    /// Exercise the real AppKit Settings sheet and quit lifecycle.
    /// whole quit path with its own timing and the real run loop, and AppKit's
    /// real `terminate`. Only the alerts and the Apple event are replaced.
    /// After the quit path has closed Settings, AppKit puts the first
    /// `terminate` to the delegate: no second attempt, and nothing to explain.
    ///
    /// The host cannot quit. The application delegate is replaced by one that
    /// answers "cancel" once LLMmini's own decision, here Keep Working, has
    /// been taken; and whatever is still pending when the test ends no longer
    /// reaches AppKit.
    func testAfterTheQuitPathClosesSettingsAppKitPutsTheFirstTerminateToTheDelegate() async throws {
        @MainActor final class Recorder: NSObject, NSApplicationDelegate {
            var asked = 0
            var decide: (@MainActor () -> Void)?
            func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
                asked += 1
                decide?()
                return .terminateCancel
            }
        }
        guard NSApp.modalWindow == nil, QuitClosableSheets.shared.attached(in: NSApp.windows) == .nothing else {
            throw XCTSkip("The test host shows a sheet or an app-modal window of its own")
        }
        try await withSettingsSheet { window, state in
            ApplicationDelegate.workInProgress = { true }
            let probe = Probe()
            probe.keepsWorking = true
            let delegate = makeDelegate(probe)
            let appKit = ApplicationDelegate.Actions.appKit
            delegate.actions.terminate = {
                probe.terminations += 1
                probe.attachedAtTerminate.append(QuitClosableSheets.shared.attached(in: NSApp.windows))
                appKit.terminate()
            }
            delegate.actions.isAppModal = appKit.isAppModal
            delegate.actions.attachedSheets = appKit.attachedSheets
            delegate.actions.onRunLoop = appKit.onRunLoop
            delegate.actions.sheetCloseTimeout = appKit.sheetCloseTimeout
            delegate.actions.sheetLeaveGrace = appKit.sheetLeaveGrace

            let host = savedReceiver
            let hostActions = host?.actions
            host?.actions.confirmStoppingWork = { false }
            host?.actions.explain = { _ in }
            let recorder = Recorder()
            recorder.decide = { [weak delegate] in
                guard let delegate else { return }
                probe.decisions.append(delegate.decideTermination { probe.replies.append($0) })
            }
            let applicationDelegate = NSApp.delegate
            NSApp.delegate = recorder
            defer {
                // Whatever is still pending must not reach AppKit once the
                // host has its own delegate back.
                delegate.actions.terminate = {}
                NSApp.delegate = applicationDelegate
                if let host, let hostActions { host.actions = hostActions }
            }
            guard NSApp.delegate === recorder else {
                throw XCTSkip("The test host does not accept another application delegate")
            }

            XCTAssertEqual(delegate.requestQuit(.outside), .accepted)
            XCTAssertEqual(probe.terminations, 0, "terminate is not called while Settings is attached")
            try await until("AppKit to ask, or the request to be given up") {
                recorder.asked > 0 || !probe.explained.isEmpty
            }
            XCTAssertEqual(recorder.asked, 1, "AppKit put terminate to the delegate")
            XCTAssertEqual(probe.terminations, 1, "The first terminate after Settings has closed is taken")
            XCTAssertEqual(probe.attachedAtTerminate, [.nothing])
            XCTAssertEqual(probe.decisions, [.terminateCancel])
            XCTAssertEqual(probe.questions, 1)
            XCTAssertEqual(probe.heldReplies, [true], "The sender is told the quit was cancelled")
            XCTAssertTrue(probe.explained.isEmpty)
            XCTAssertFalse(state.showsSettings)
            XCTAssertNil(window.attachedSheet)
            XCTAssertFalse(delegate.quitRequestInProgress)

            try await Task.sleep(for: .milliseconds(700))
            XCTAssertEqual(probe.terminations, 1, "No second attempt")
            XCTAssertEqual(recorder.asked, 1)
            XCTAssertTrue(probe.explained.isEmpty)
            withExtendedLifetime(recorder) {}
        }
    }

    func testQuitCancelledWithKeepWorkingAfterSettingsClosedLeavesTheWindowUsable() async throws {
        try await withSettingsSheet { window, state in
            ApplicationDelegate.workInProgress = { true }
            let probe = Probe()
            probe.runsDeferredAtOnce = true
            probe.keepsWorking = true
            probe.windows = [window]
            let delegate = makeDelegate(probe)

            XCTAssertEqual(delegate.requestQuit(.outside), .accepted)
            try await until("the question about the working model") { probe.questions == 1 }
            XCTAssertEqual(probe.terminations, 1)
            XCTAssertEqual(probe.decisions, [.terminateCancel])
            XCTAssertTrue(probe.replies.isEmpty)
            XCTAssertEqual(probe.heldReplies, [true], "The sender is told the quit was cancelled")
            XCTAssertTrue(probe.explained.isEmpty)
            XCTAssertFalse(delegate.quitRequestInProgress)
            XCTAssertFalse(state.showsSettings)
            XCTAssertNil(window.attachedSheet)

            // The window answers its own controls, and Settings opens again.
            let content = try XCTUnwrap(window.contentView)
            let open = try XCTUnwrap(quitTestAXNodes(in: content).first { $0.identifier == "host.openSettings" })
            XCTAssertTrue(open.press())
            try await until("Settings to reopen") {
                state.showsSettings && window.attachedSheet != nil && QuitClosableSheets.shared.hasPresentedSheet
            }
        }
    }

    private struct LayeredHost: View {
        @Bindable var state: SheetState
        var body: some View {
            Color.clear.frame(width: 600, height: 420)
                .sheet(isPresented: $state.showsOuter) {
                    Text(verbatim: "Outer").frame(width: 320, height: 220)
                        .closesForQuitRequest(when: state.outerIsSafe) {
                            state.closed.append("outer")
                            state.showsOuter = false
                        }
                        .sheet(isPresented: $state.showsInner) {
                            Text(verbatim: "Inner").frame(width: 220, height: 120)
                                .closesForQuitRequest(when: state.innerIsSafe) {
                                    state.closed.append("inner")
                                    state.showsInner = false
                                }
                        }
                }
        }
    }

    /// A window with a sheet and, unless `layers` is 1, a sheet of that sheet.
    private func withLayeredSheets(outerIsSafe: Bool, innerIsSafe: Bool, layers: Int = 2,
                                   _ body: (NSWindow, SheetState) async throws -> Void) async throws {
        let state = SheetState()
        state.outerIsSafe = outerIsSafe
        state.innerIsSafe = innerIsSafe
        let window = offscreenWindow(LayeredHost(state: state), size: .init(width: 600, height: 420))
        defer {
            state.showsInner = false
            state.showsOuter = false
            close(window)
        }
        try await Task.sleep(for: .milliseconds(150))
        state.showsOuter = true
        try await until("the sheet") { window.attachedSheet != nil }
        if layers > 1 {
            state.showsInner = true
            try await until("the sheet of the sheet") { window.attachedSheet?.attachedSheet != nil }
        }
        try await body(window, state)
    }

    func testSheetsLLMminiMayCloseAreClosedOneLayerAtATimeBeforeTerminate() async throws {
        try await withLayeredSheets(outerIsSafe: true, innerIsSafe: true) { window, state in
            let probe = Probe()
            probe.runsDeferredAtOnce = true
            probe.windows = [window]
            let delegate = makeDelegate(probe)
            XCTAssertEqual(probe.attachedNow, .closable)

            XCTAssertEqual(delegate.requestQuit(.outside), .accepted)
            try await until("the quit decision") { probe.terminations == 1 }

            XCTAssertEqual(state.closed, ["inner", "outer"])
            XCTAssertEqual(probe.attachedAtTerminate, [.nothing])
            XCTAssertNil(window.attachedSheet)
            XCTAssertTrue(probe.explained.isEmpty)
        }
    }

    /// A sheet LLMmini may close is kept while it shows a question of its own
    /// (Settings with "Erase all chats?" on top). Nothing is answered for the
    /// user, `terminate` is not called, and the user is told.
    func testClosableSheetShowingItsOwnQuestionIsKeptAndTheUserIsTold() async throws {
        try await withLayeredSheets(outerIsSafe: true, innerIsSafe: false) { window, state in
            let probe = Probe()
            probe.runsDeferredAtOnce = true
            probe.windows = [window]
            let delegate = makeDelegate(probe)
            XCTAssertEqual(probe.attachedNow, .kept)

            XCTAssertEqual(delegate.requestQuit(.outside), .accepted)
            try await until("the explanation") { !probe.explained.isEmpty }
            XCTAssertEqual(probe.explained, [.blockedByOpenRequest(.quit)])
            XCTAssertEqual(probe.terminations, 0)
            XCTAssertEqual(probe.heldReplies, [true])
            XCTAssertEqual(state.closed, [])
            XCTAssertTrue(state.showsOuter)
            XCTAssertTrue(state.showsInner)
            XCTAssertNotNil(window.attachedSheet?.attachedSheet)

            // With the question answered, the same sheet closes for the next request.
            state.showsInner = false
            try await until("the question to close") { probe.attachedNow == .closable && QuitClosableSheets.shared.hasPresentedSheet }
            XCTAssertEqual(delegate.requestQuit(.outside), .accepted)
            try await until("the quit decision") { probe.terminations == 1 }
            XCTAssertEqual(state.closed, ["outer"])
            XCTAssertEqual(probe.attachedAtTerminate, [.nothing])
            XCTAssertEqual(probe.explained, [.blockedByOpenRequest(.quit)])
        }
    }

    /// The order with a sheet that stays under one that may be closed: the
    /// upper one is closed, the lower one is kept, `terminate` is not called.
    func testSheetLLMminiMayCloseOverOneItMayNotIsClosedAndTheUserIsTold() async throws {
        try await withLayeredSheets(outerIsSafe: false, innerIsSafe: true) { window, state in
            let probe = Probe()
            probe.runsDeferredAtOnce = true
            probe.windows = [window]
            let delegate = makeDelegate(probe)

            XCTAssertEqual(delegate.requestQuit(.menu), .accepted)
            try await until("the explanation") { !probe.explained.isEmpty }

            XCTAssertEqual(state.closed, ["inner"])
            XCTAssertEqual(probe.explained, [.blockedByOpenRequest(.quit)])
            XCTAssertEqual(probe.terminations, 0)
            XCTAssertTrue(state.showsOuter)
            XCTAssertNotNil(window.attachedSheet)
            XCTAssertFalse(delegate.quitRequestInProgress)
        }
    }

    /// The model library with "Load … beyond the memory budget?" above it on
    /// the same window. The question is the user's to answer, and the sheet
    /// under it stays where it is: closing it would take it away from under a
    /// question that is still open. `terminate` is not called and the user is
    /// told. Once the question is answered, the next request closes the sheet.
    func testRegisteredSheetUnderAQuestionOnTheSameWindowIsNotClosed() async throws {
        @MainActor final class Answer { var value: NSApplication.ModalResponse? }
        try await withLayeredSheets(outerIsSafe: true, innerIsSafe: true, layers: 1) { window, state in
            let library = try XCTUnwrap(window.attachedSheet)
            // As `ModelMemoryConfirmation` asks: a critical alert on the window itself.
            let question = NSAlert()
            question.alertStyle = .critical
            question.messageText = "N29"
            question.addButton(withTitle: "Cancel")
            question.addButton(withTitle: "Load anyway")
            let answer = Answer()
            question.beginSheetModal(for: window) { answer.value = $0 }
            defer { if question.window.sheetParent != nil { window.endSheet(question.window) } }
            try await until("the question") { question.window.isVisible && question.window.sheetParent != nil }

            let probe = Probe()
            probe.runsDeferredAtOnce = true
            probe.windows = [window]
            let delegate = makeDelegate(probe)
            XCTAssertEqual(probe.attachedNow, .kept)
            XCTAssertFalse(QuitClosableSheets.shared.hasPresentedSheet, "Nothing LLMmini may close is on top")

            XCTAssertEqual(delegate.requestQuit(.outside), .accepted)
            try await until("the explanation") { !probe.explained.isEmpty || probe.terminations > 0 }

            XCTAssertEqual(state.closed, [], "The sheet under the question is not closed")
            XCTAssertTrue(state.showsOuter)
            XCTAssertTrue(library.sheetParent === window)
            XCTAssertNil(answer.value, "The question is not answered for the user")
            XCTAssertTrue(question.window.isVisible)
            XCTAssertEqual(probe.terminations, 0)
            XCTAssertEqual(probe.explained, [.blockedByOpenRequest(.quit)])
            XCTAssertEqual(probe.heldReplies, [true])

            window.endSheet(question.window, returnCode: .alertFirstButtonReturn)
            try await until("the question to close") {
                answer.value != nil && probe.attachedNow == .closable && QuitClosableSheets.shared.hasPresentedSheet
            }
            XCTAssertEqual(delegate.requestQuit(.outside), .accepted)
            try await until("the quit decision") { probe.terminations == 1 }
            XCTAssertEqual(state.closed, ["outer"])
            XCTAssertEqual(probe.attachedAtTerminate, [.nothing])
        }
    }

    /// The registration is for a sheet. The same view shown in a window of its
    /// own (or embedded in another view) stands in nobody's way and is left alone.
    func testViewThatIsNotShownAsASheetIsNotClosed() async throws {
        var closes = 0
        let window = offscreenWindow(Text(verbatim: "Not a sheet").frame(width: 300, height: 200)
            .closesForQuitRequest { closes += 1 }, size: .init(width: 300, height: 200))
        defer { close(window) }
        try await Task.sleep(for: .milliseconds(200))
        let probe = Probe()
        probe.windows = [window]
        let delegate = makeDelegate(probe)
        XCTAssertEqual(probe.attachedNow, .nothing)

        XCTAssertEqual(delegate.requestQuit(.menu), .cancelled)

        XCTAssertEqual(probe.terminations, 1)
        XCTAssertEqual(closes, 0)
        XCTAssertTrue(window.isVisible)
    }

    /// A sheet LLMmini may usually close is kept while it has work in progress
    /// that closing would abort, such as Settings installing a skill.
    func testSheetWithWorkInProgressIsKeptUntilTheWorkIsDone() async throws {
        try await withLayeredSheets(outerIsSafe: false, innerIsSafe: true, layers: 1) { window, state in
            let probe = Probe()
            probe.runsDeferredAtOnce = true
            probe.windows = [window]
            let delegate = makeDelegate(probe)
            XCTAssertEqual(probe.attachedNow, .kept)

            XCTAssertEqual(delegate.requestQuit(.outside), .accepted)
            try await until("the explanation") { !probe.explained.isEmpty }
            XCTAssertEqual(probe.explained, [.blockedByOpenRequest(.quit)])
            XCTAssertEqual(probe.terminations, 0)
            XCTAssertEqual(state.closed, [])
            XCTAssertTrue(state.showsOuter)

            state.outerIsSafe = true
            try await until("the work to end") { probe.attachedNow == .closable }
            XCTAssertEqual(delegate.requestQuit(.outside), .accepted)
            try await until("the quit decision") { probe.terminations == 1 }
            XCTAssertEqual(state.closed, ["outer"])
            XCTAssertEqual(probe.attachedAtTerminate, [.nothing])
        }
    }

    // MARK: - Still stopping, and the texts

    /// An earlier quit ran out of time and its work is still stopping. A
    /// request from outside is turned down like any repeated Quit, and says so.
    func testRequestWhileEarlierWorkIsStillStoppingIsExplained() async throws {
        let probe = Probe()
        let delegate = makeDelegate(probe)
        let started = Gate(), release = Gate(), ended = Gate()
        delegate.install(cancelled: { ended.open() }) {
            started.open()
            await release.wait()
            return true
        }
        XCTAssertEqual(delegate.decideTermination { probe.replies.append($0) }, .terminateLater)
        await started.wait()
        delegate.expirePendingQuitForTesting()
        XCTAssertEqual(probe.replies, [false])
        XCTAssertTrue(probe.explained.isEmpty, "The notice starts from the run loop, after the reply")
        probe.runDeferred()
        XCTAssertEqual(probe.explained, [.stillStopping])

        XCTAssertEqual(delegate.requestQuit(.outside), .cancelled)

        XCTAssertEqual(probe.terminations, 1)
        XCTAssertEqual(probe.decisions, [.terminateCancel])
        XCTAssertEqual(probe.explained, [.stillStopping],
                       "The sender is answered \"cancelled\" before the notice is shown again")
        probe.runDeferred()
        XCTAssertEqual(probe.explained, [.stillStopping, .stillStopping])
        XCTAssertEqual(probe.replies, [false])
        release.open()
        await ended.wait()
    }

    private static let shippedLanguages = ["ru", "de", "es", "fr", "it", "pt-BR", "nl", "pl", "uk", "tr",
                                           "zh-Hans", "zh-Hant", "ja", "ko", "hi", "id", "vi", "th"]

    /// The translation of a catalog key in one shipped language, nil when the
    /// catalog has none.
    private func translation(of key: String, in language: String) throws -> String? {
        let bundle = try XCTUnwrap(Bundle.main.url(forResource: language, withExtension: "lproj").flatMap(Bundle.init(url:)))
        let translated = bundle.localizedString(forKey: key, value: "MISSING_N29_TRANSLATION", table: nil)
        return translated == "MISSING_N29_TRANSLATION" || translated == key || translated.isEmpty ? nil : translated
    }

    /// Each request that is given up has its own words: what was not done,
    /// and what to do about it.
    func testBlockedRequestTextsAreTranslatedInEveryShippedLanguage() throws {
        let refusals: [QuitRefusal] = [.blockedByOpenRequest(.quit), .blockedByOpenRequest(.restart),
                                       .blockedByOpenRequest(.update), .askedDuringDialog(.quit),
                                       .askedDuringDialog(.restart), .askedDuringDialog(.update)]
        XCTAssertEqual(Set(refusals.compactMap(\.messageKey)).count, refusals.count, "A message of its own for each")
        // What was not done is the title: a quit, a restart or an update.
        XCTAssertEqual(QuitRefusal.blockedByOpenRequest(.restart).titleKey, QuitRefusal.askedDuringDialog(.restart).titleKey)
        XCTAssertEqual(QuitRefusal.blockedByOpenRequest(.update).titleKey, QuitRefusal.askedDuringDialog(.update).titleKey)
        XCTAssertEqual(Set(refusals.map(\.titleKey)).count, 4)
        for refusal in refusals {
            for key in [refusal.titleKey, try XCTUnwrap(refusal.messageKey)] {
                for language in Self.shippedLanguages {
                    XCTAssertNotNil(try translation(of: key, in: language), language + ": " + key)
                }
            }
            XCTAssertFalse(refusal.title.isEmpty)
            XCTAssertFalse(refusal.message.isEmpty)
        }
    }

    /// Where a notice tells the user to choose the Quit command, it names the
    /// command the way the menu of that language shows it. ru, uk and pl said
    /// «Выйти», «Вийти» and "Zamknij" while their menus say «Завершить
    /// LLMmini», «Завершити LLMmini» and "Zakończ LLMmini"; their notices now
    /// carry the menu title itself. The other languages name the command by
    /// its word in the menu title, which is checked the same way.
    func testNoticesNameTheQuitCommandAsTheMenuShowsIt() throws {
        let menuTitle = "Quit LLMmini"
        let choose: [QuitRefusal] = [.stillStopping, .workDidNotStop(detail: nil), .askedDuringDialog(.quit)]
        for language in ["ru", "uk", "pl"] {
            let command = try XCTUnwrap(try translation(of: menuTitle, in: language), language)
            for notice in choose + [.blockedByOpenRequest(.quit)] {
                let text = try XCTUnwrap(try translation(of: try XCTUnwrap(notice.messageKey), in: language), language)
                XCTAssertTrue(text.contains(command), "\(language): \(text) does not name \(command)")
            }
        }
        let commandWord = ["de": "Beenden", "es": "Salir", "fr": "Quitter", "hi": "बंद करें", "id": "Keluar",
                           "it": "Esci", "ja": "終了", "ko": "종료", "nl": "Afsluiten", "pt-BR": "Sair", "th": "ออก",
                           "tr": "Çık", "vi": "Thoát", "zh-Hans": "退出", "zh-Hant": "結束"]
        XCTAssertEqual(Set(commandWord.keys).union(["ru", "uk", "pl"]), Set(Self.shippedLanguages))
        for (language, word) in commandWord {
            let command = try XCTUnwrap(try translation(of: menuTitle, in: language), language)
            XCTAssertTrue(command.localizedCaseInsensitiveContains(word), "\(language): the menu says \(command)")
            for notice in choose {
                let text = try XCTUnwrap(try translation(of: try XCTUnwrap(notice.messageKey), in: language), language)
                XCTAssertTrue(text.contains(word), "\(language): \(text) does not name \(word)")
            }
        }
    }

    // MARK: - Restart LLMmini, updates, the Quit command

    /// The Setup row's button is pressed inside the Settings sheet, where a
    /// bare `terminate` would be ignored: Settings closes first, then the quit
    /// is decided, and the app is relaunched once.
    func testRestartPressedInsideSettingsClosesSettingsThenRelaunchesOnce() async throws {
        let client = MacOSPermissionSpy()
        client.requestApplies = false
        client.values = [.screenRecording: .notAllowed, .accessibility: .allowed,
                         .microphone: .allowed, .speechRecognition: .allowed]
        let permissions = MacOSPermissions(client: client)
        let probe = Probe()
        probe.runsDeferredAtOnce = true
        let delegate = makeDelegate(probe)
        delegate.install { true }
        var launches = 0, restarts = 0
        try await withSettingsSheet(section: .setup, permissions: permissions, relaunch: {
            restarts += 1
            AppLanguagePolicy.relaunch(using: delegate, launch: { launches += 1 })
        }) { window, state in
            probe.windows = [window]
            // By title: on the Setup page every control reports the page's own
            // accessibility identifier, which overrides the ones set inside it.
            @MainActor func buttons(_ title: String) -> [QuitTestAXNode] {
                guard let content = window.attachedSheet?.contentView else { return [] }
                return quitTestAXNodes(in: content).filter { $0.label == title }
            }
            let allow = String(localized: "Allow…")
            let restart = String(localized: "Restart LLMmini")
            try await until("the Setup page") { buttons(allow).count == 1 }
            XCTAssertEqual(buttons(restart).count, 0)
            XCTAssertTrue(try XCTUnwrap(buttons(allow).first).press())
            try await until("the restart button") { buttons(restart).count == 1 }
            XCTAssertEqual(client.requests, [.screenRecording])
            XCTAssertEqual(probe.terminations, 0)

            XCTAssertTrue(try XCTUnwrap(buttons(restart).first).press())
            XCTAssertEqual(restarts, 1)
            try await until("the quit decision") { probe.terminations == 1 }

            XCTAssertEqual(probe.attachedAtTerminate, [.nothing], "Settings had gone before terminate was called")
            XCTAssertFalse(state.showsSettings)
            XCTAssertNil(window.attachedSheet)
            XCTAssertEqual(probe.decisions, [.terminateLater])
            try await until("the reply") { probe.replies == [true] }
            XCTAssertEqual(launches, 0, "The helper starts only when the app really terminates")
            delegate.applicationWillTerminate(Notification(name: NSApplication.willTerminateNotification))
            delegate.applicationWillTerminate(Notification(name: NSApplication.willTerminateNotification))
            XCTAssertEqual(launches, 1)
            XCTAssertEqual(restarts, 1)
            XCTAssertTrue(probe.explained.isEmpty)
        }
    }

    func testRestartAsksAboutWorkingModelAndRelaunchesOnceWhenConfirmed() async throws {
        ApplicationDelegate.workInProgress = { true }
        let probe = Probe()
        probe.runsDeferredAtOnce = true
        probe.keepsWorking = false
        let delegate = makeDelegate(probe)
        delegate.install { true }
        var launches = 0

        AppLanguagePolicy.relaunch(using: delegate, launch: { launches += 1 })

        XCTAssertEqual(probe.terminations, 1)
        XCTAssertEqual(probe.questions, 1)
        XCTAssertEqual(probe.decisions, [.terminateLater])
        try await until("the reply") { probe.replies == [true] }
        XCTAssertEqual(launches, 0, "The helper starts only when the app really terminates")
        delegate.applicationWillTerminate(Notification(name: NSApplication.willTerminateNotification))
        delegate.applicationWillTerminate(Notification(name: NSApplication.willTerminateNotification))
        XCTAssertEqual(launches, 1)
        XCTAssertTrue(probe.explained.isEmpty)
    }

    /// "Keep Working" on a restart must not leave the restart armed for the
    /// next, unrelated Quit.
    func testKeepWorkingDropsTheRestartSoALaterQuitDoesNotRelaunch() async throws {
        ApplicationDelegate.workInProgress = { true }
        let probe = Probe()
        probe.runsDeferredAtOnce = true
        probe.keepsWorking = true
        let delegate = makeDelegate(probe)
        delegate.install { true }
        var launches = 0

        AppLanguagePolicy.relaunch(using: delegate, launch: { launches += 1 })
        XCTAssertEqual(probe.questions, 1)
        XCTAssertEqual(probe.decisions, [.terminateCancel])
        XCTAssertTrue(probe.explained.isEmpty)

        probe.keepsWorking = false
        _ = delegate.requestQuit(.menu)
        XCTAssertEqual(probe.decisions, [.terminateCancel, .terminateLater])
        try await until("the reply") { probe.replies == [true] }
        delegate.applicationWillTerminate(Notification(name: NSApplication.willTerminateNotification))
        XCTAssertEqual(launches, 0)
    }

    /// A restart that asked for a quit which cannot be attempted is off, and
    /// the notice says so in its own words: "quit again" would not restart
    /// anything. It must not happen at a later, unrelated Quit either.
    func testRestartThatCannotBeAttemptedIsDroppedAndNamedInTheNotice() async throws {
        let probe = Probe()
        probe.runsDeferredAtOnce = true
        probe.attached = .kept
        let delegate = makeDelegate(probe)
        delegate.install { true }
        var launches = 0

        AppLanguagePolicy.relaunch(using: delegate, launch: { launches += 1 })
        try await until("the explanation") { !probe.explained.isEmpty }

        XCTAssertEqual(probe.explained, [.blockedByOpenRequest(.restart)])
        XCTAssertEqual(probe.explained.first?.titleKey, "LLMmini did not restart")
        XCTAssertEqual(probe.explained.first?.messageKey,
                       "Answer or close the open request first, then restart LLMmini again.")
        XCTAssertEqual(probe.terminations, 0)

        probe.attached = .nothing
        _ = delegate.requestQuit(.menu)
        XCTAssertEqual(probe.decisions, [.terminateLater])
        try await until("the reply") { probe.replies == [true] }
        delegate.applicationWillTerminate(Notification(name: NSApplication.willTerminateNotification))
        XCTAssertEqual(launches, 0, "A restart that was reported as not done must not happen later")
    }

    /// The same for an update. Its staged download is discarded when the
    /// hand-off is cancelled, so the notice says that the update was not
    /// installed and has to be started again.
    func testUpdateThatCannotBeAttemptedIsDroppedAndNamedInTheNotice() async throws {
        let probe = Probe()
        probe.runsDeferredAtOnce = true
        probe.attached = .kept
        let delegate = makeDelegate(probe)
        delegate.install { true }
        var handOffs = 0, cancelledHandOffs = 0

        try delegate.requestTerminationHandoff(launch: { handOffs += 1 }, cancelled: { cancelledHandOffs += 1 })
        XCTAssertEqual(delegate.requestQuit(.app), .accepted)
        try await until("the explanation") { !probe.explained.isEmpty }

        XCTAssertEqual(probe.explained, [.blockedByOpenRequest(.update)])
        XCTAssertEqual(probe.explained.first?.titleKey, "The update was not installed")
        XCTAssertEqual(probe.explained.first?.messageKey,
                       "Answer or close the open request first, then start the update again.")
        XCTAssertEqual(probe.terminations, 0)
        XCTAssertEqual(cancelledHandOffs, 1)

        probe.attached = .nothing
        _ = delegate.requestQuit(.menu)
        XCTAssertEqual(probe.decisions, [.terminateLater])
        try await until("the reply") { probe.replies == [true] }
        delegate.applicationWillTerminate(Notification(name: NSApplication.willTerminateNotification))
        XCTAssertEqual(handOffs, 0, "An update that was reported as not installed must not start later")
        XCTAssertEqual(cancelledHandOffs, 1)
    }

    /// AppKit's Quit command ends in `terminate`, which is ignored while a
    /// sheet is attached, so Command-Q did nothing then. LLMmini's own command
    /// goes through the quit request path.
    func testQuitCommandOfTheAppMenuIsNotAppKitsTerminate() throws {
        guard let items = NSApp.mainMenu?.items.first?.submenu?.items, !items.isEmpty else {
            throw XCTSkip("The test host has not built its app menu")
        }
        let quit = items.filter {
            $0.keyEquivalent == "q"
                && $0.keyEquivalentModifierMask.intersection(.deviceIndependentFlagsMask) == .command
        }
        XCTAssertEqual(quit.count, 1, "One Quit command with Command-Q")
        XCTAssertNotEqual(quit.first?.action, #selector(NSApplication.terminate(_:)))
        XCTAssertNotNil(quit.first?.action)
    }

    /// For the host's own delegate, whose shutdown must never start: `terminate`
    /// is only counted, and "A model is still working" is answered Keep Working.
    private func countingActions(_ probe: Probe) -> ApplicationDelegate.Actions {
        ApplicationDelegate.Actions(
            terminate: {
                probe.terminations += 1
                probe.attachedAtTerminate.append(probe.attachedNow)
            },
            confirmStoppingWork: {
                probe.questions += 1
                return false
            },
            explain: { probe.explained.append($0) },
            isAppModal: { false },
            attachedSheets: { probe.attachedNow },
            onRunLoop: { work in work() },
            holdAppleEventReply: { nil },
            sheetCloseTimeout: .seconds(5),
            sheetLeaveGrace: .milliseconds(150))
    }

    /// Command-Q as AppKit hands it to the app's real menu. LLMmini replaced
    /// AppKit's Quit command, so this command is what quits the app from the
    /// keyboard and the menu: with nothing attached it calls `terminate` in
    /// its own event; with a sheet LLMmini may not close it does not, and the
    /// user is told.
    ///
    /// The command belongs to the host's own delegate. Its AppKit side only
    /// counts here, so the host's shutdown never starts, and it gets its own
    /// side back only once the request has ended. The sheet is on a window
    /// that is not key, in a host that is not active.
    func testCommandQInTheAppMenuCallsTerminateAndWithASheetTellsTheUserInstead() async throws {
        guard let host = savedReceiver, let menu = NSApp.mainMenu, NSApp.modalWindow == nil else {
            throw XCTSkip("The test host has no app menu, or its delegate is not registered for the quit event")
        }
        func commandQItems(_ menu: NSMenu) -> [NSMenuItem] {
            var found: [NSMenuItem] = []
            for item in menu.items {
                if item.keyEquivalent == "q",
                   item.keyEquivalentModifierMask.intersection(.deviceIndependentFlagsMask) == .command {
                    found.append(item)
                }
                if let submenu = item.submenu { found += commandQItems(submenu) }
            }
            return found
        }
        let quit = commandQItems(menu)
        guard quit.count == 1, let action = quit.first?.action, action != #selector(NSApplication.terminate(_:)) else {
            return XCTFail("Command-Q must belong to LLMmini's own Quit command alone")
        }
        // Where SwiftUI says which object it hands delegate calls to, that is
        // the delegate examined here.
        if let forwarded = (NSApp.delegate as? NSObject)?.forwardingTarget(
            for: #selector(ApplicationDelegate.handleQuitAppleEvent(_:withReplyEvent:))) as? ApplicationDelegate {
            guard forwarded === host else { return XCTFail("The Quit command belongs to another delegate") }
        }
        guard !host.quitRequestInProgress else {
            throw XCTSkip("The test host is already acting on a quit request")
        }
        let commandQ = try XCTUnwrap(NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: .command,
            timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: 0, context: nil,
            characters: "q", charactersIgnoringModifiers: "q", isARepeat: false, keyCode: 12))
        let original = host.actions
        addTeardownBlock { @MainActor in
            for _ in 0..<500 where host.quitRequestInProgress { try? await Task.sleep(for: .milliseconds(20)) }
            // Still acting on a request: the counting side stays, because the
            // real one could quit the host.
            if !host.quitRequestInProgress { host.actions = original }
        }
        ApplicationDelegate.workInProgress = { true }

        let free = Probe()
        host.actions = countingActions(free)
        guard menu.performKeyEquivalent(with: commandQ) else {
            return XCTFail("The Quit command did not take Command-Q")
        }
        XCTAssertEqual(free.terminations, 1, "With nothing attached the command calls terminate in its own event")
        XCTAssertEqual(free.attachedAtTerminate.first, .nothing)
        // A `terminate` that is only counted reads as one AppKit did not put
        // to the delegate: it is tried again, then the request is given up.
        try await until("the request to end") { !free.explained.isEmpty && !host.quitRequestInProgress }
        XCTAssertEqual(free.explained, [.blockedByOpenRequest(.quit)])
        XCTAssertEqual(free.questions, 0)

        let (window, sheet) = try await windowWithUnregisteredSheet()
        defer { close(window) }
        let blocked = Probe()
        blocked.windows = [window]
        host.actions = countingActions(blocked)
        guard menu.performKeyEquivalent(with: commandQ) else {
            return XCTFail("With a sheet attached the Quit command did not take Command-Q")
        }
        try await until("the explanation") { !blocked.explained.isEmpty && !host.quitRequestInProgress }
        XCTAssertEqual(blocked.explained, [.blockedByOpenRequest(.quit)])
        XCTAssertEqual(blocked.terminations, 0, "terminate is never called into a sheet")
        XCTAssertEqual(blocked.questions, 0)
        XCTAssertTrue(window.attachedSheet === sheet, "The sheet stays as it was")
    }
}
