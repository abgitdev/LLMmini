import CoreGraphics
import MLXLMCommon
import XCTest
@testable import LLMini

@MainActor
private final class FakeComputerPermissions: ComputerPermissionProviding {
    var state: ComputerPermissionState
    private(set) var screenRequests = 0
    private(set) var accessibilityRequests = 0

    init(state: ComputerPermissionState) {
        self.state = state
    }

    func currentState() -> ComputerPermissionState { state }
    func requestScreenCapture() -> Bool {
        screenRequests += 1
        return state.screenCapture
    }
    func requestAccessibility() -> Bool {
        accessibilityRequests += 1
        return state.accessibility
    }
}

private actor FakeComputerWindows: ComputerWindowProviding {
    var candidates: [ComputerWindowIdentity]
    var preview: ComputerPreview
    private(set) var captures = 0
    private(set) var validations = 0
    private(set) var listings = 0

    init(target: ComputerWindowIdentity) {
        candidates = [target]
        preview = ComputerPreview(
            imageData: Data([1, 2, 3]),
            width: 320,
            height: 200,
            targetName: target.displayName
        )
    }

    func availableWindows() async throws -> [ComputerWindowIdentity] {
        listings += 1
        return candidates
    }

    func validate(_ target: ComputerWindowIdentity) async throws {
        validations += 1
        guard candidates.contains(target) else {
            throw ComputerUseError.targetChanged
        }
    }

    func capture(_ target: ComputerWindowIdentity) async throws -> ComputerPreview {
        captures += 1
        return preview
    }

    func captureCount() -> Int { captures }
    func validationCount() -> Int { validations }
    func listingCount() -> Int { listings }
    func replaceCandidates(_ candidates: [ComputerWindowIdentity]) { self.candidates = candidates }
}

/// A deterministic suspension at the permission-to-arm boundary; never calls
/// ScreenCaptureKit, AX or an actual model runtime.
private actor BlockingComputerPreparationWindows: ComputerWindowProviding {
    enum Stage: Equatable, Sendable { case listing, validation }
    private let target: ComputerWindowIdentity
    private let stage: Stage
    private let entered: ComputerAsyncLatch
    private let release: ComputerAsyncLatch

    init(target: ComputerWindowIdentity, stage: Stage,
         entered: ComputerAsyncLatch, release: ComputerAsyncLatch) {
        self.target = target
        self.stage = stage
        self.entered = entered
        self.release = release
    }

    func availableWindows() async throws -> [ComputerWindowIdentity] {
        if stage == .listing { await suspend() }
        return [target]
    }

    func validate(_ target: ComputerWindowIdentity) async throws {
        guard target == self.target else { throw ComputerUseError.targetChanged }
        if stage == .validation { await suspend() }
    }

    func capture(_ target: ComputerWindowIdentity) async throws -> ComputerPreview {
        throw ComputerUseError.noActiveRun
    }

    private func suspend() async {
        await entered.open()
        await release.wait()
    }
}

private actor BlockingComputerWindows: ComputerWindowProviding {
    private let target: ComputerWindowIdentity
    private let entered: ComputerAsyncLatch
    private let release: ComputerAsyncLatch
    private let preview: ComputerPreview

    init(
        target: ComputerWindowIdentity,
        entered: ComputerAsyncLatch,
        release: ComputerAsyncLatch
    ) {
        self.target = target
        self.entered = entered
        self.release = release
        self.preview = ComputerPreview(
            imageData: Data([4, 5, 6]),
            width: 320,
            height: 200,
            targetName: target.displayName
        )
    }

    func availableWindows() async throws -> [ComputerWindowIdentity] { [target] }

    func validate(_ target: ComputerWindowIdentity) async throws {
        guard target == self.target else { throw ComputerUseError.targetChanged }
    }

    func capture(_ target: ComputerWindowIdentity) async throws -> ComputerPreview {
        try await validate(target)
        await entered.open()
        await release.wait()
        try Task.checkCancellation()
        return preview
    }
}

private actor FakeCaptureStreamLifecycle: ComputerCaptureStreamLifecycle {
    private let startEntered: ComputerAsyncLatch
    private let allowStart: ComputerAsyncLatch
    private let stopEntered: ComputerAsyncLatch
    private let allowStop: ComputerAsyncLatch
    private(set) var starts = 0
    private(set) var stops = 0

    init(
        startEntered: ComputerAsyncLatch,
        allowStart: ComputerAsyncLatch,
        stopEntered: ComputerAsyncLatch,
        allowStop: ComputerAsyncLatch
    ) {
        self.startEntered = startEntered
        self.allowStart = allowStart
        self.stopEntered = stopEntered
        self.allowStop = allowStop
    }

    func start() async throws {
        starts += 1
        await startEntered.open()
        await allowStart.wait()
    }

    func stop() async {
        stops += 1
        await stopEntered.open()
        await allowStop.wait()
    }

    func counts() -> (starts: Int, stops: Int) { (starts, stops) }
}

private actor FakeComputerAccessibility: ComputerAccessibilityProviding {
    var snapshot = ComputerAXSnapshot(
        snapshotID: "snapshot-1",
        modelText: "{\"snapshotID\":\"snapshot-1\",\"elements\":[]}",
        elementCount: 1
    )
    var element = ComputerElementDescription(
        snapshotID: "snapshot-1",
        elementID: "e1",
        role: "AXButton",
        subrole: nil,
        title: "Continue",
        supportedActions: [.press],
        valueIsSettable: false,
        isSecure: false
    )
    private(set) var actions: [ComputerAXAction] = []
    private(set) var texts: [String] = []
    private(set) var clearCount = 0

    func inspect(_ target: ComputerWindowIdentity) async throws -> ComputerAXSnapshot {
        snapshot
    }

    func describe(
        snapshotID: String,
        elementID: String,
        target: ComputerWindowIdentity
    ) async throws -> ComputerElementDescription {
        guard snapshotID == snapshot.snapshotID else {
            throw ComputerUseError.staleSnapshot
        }
        guard elementID == element.elementID else {
            throw ComputerUseError.unknownElement
        }
        return element
    }

    func perform(
        _ action: ComputerAXAction,
        snapshotID: String,
        elementID: String,
        target: ComputerWindowIdentity
    ) async throws {
        _ = try await describe(
            snapshotID: snapshotID,
            elementID: elementID,
            target: target
        )
        actions.append(action)
    }

    func setText(
        _ text: String,
        snapshotID: String,
        elementID: String,
        target: ComputerWindowIdentity
    ) async throws {
        _ = try await describe(
            snapshotID: snapshotID,
            elementID: elementID,
            target: target
        )
        texts.append(text)
    }

    func clear() async { clearCount += 1 }

    func recordedActions() -> [ComputerAXAction] { actions }

    func replaceElement(_ element: ComputerElementDescription) {
        self.element = element
    }
}

/// The operation tests arm one suspension only after a successful inspection,
/// so setup remains independent of whether begin() validates the live target.
private actor BoundaryComputerWindows: ComputerWindowProviding {
    private let target: ComputerWindowIdentity
    private var validationGate: (ComputerAsyncLatch, ComputerAsyncLatch)?
    private var captureGate: (ComputerAsyncLatch, ComputerAsyncLatch)?
    private var failCapture = false

    init(target: ComputerWindowIdentity) { self.target = target }

    func availableWindows() async throws -> [ComputerWindowIdentity] { [target] }

    func validate(_ target: ComputerWindowIdentity) async throws {
        guard target == self.target else { throw ComputerUseError.targetChanged }
        if let gate = validationGate {
            validationGate = nil
            await gate.0.open()
            await gate.1.wait()
        }
    }

    func capture(_ target: ComputerWindowIdentity) async throws -> ComputerPreview {
        guard target == self.target else { throw ComputerUseError.targetChanged }
        if let gate = captureGate {
            captureGate = nil
            await gate.0.open()
            await gate.1.wait()
        }
        if failCapture {
            failCapture = false
            throw ComputerUseError.captureFailed("Synthetic failed capture")
        }
        return ComputerPreview(imageData: Data([7, 8, 9]), width: 320, height: 200,
                               targetName: target.displayName)
    }

    func suspendNextValidation(entered: ComputerAsyncLatch, release: ComputerAsyncLatch) {
        validationGate = (entered, release)
    }

    func suspendNextCapture(entered: ComputerAsyncLatch, release: ComputerAsyncLatch) {
        captureGate = (entered, release)
    }

    func failNextCapture() { failCapture = true }
}

/// Unlike the older prepopulated fake, this registry requires inspect and
/// actually loses its elements on clear. Simulated failures deliberately leave
/// the registry intact so the test observes the session's invalidation fence.
private actor StatefulComputerAccessibility: ComputerAccessibilityProviding {
    private var currentSnapshotID: String?
    private var issuedSnapshots = 0
    private var actionShouldFail = false
    private let secure: Bool
    private var actionAttempts = 0
    private var textAttempts = 0
    private var clears = 0
    private var clearGate: (ComputerAsyncLatch, ComputerAsyncLatch)?

    init(secure: Bool = false) { self.secure = secure }

    func inspect(_ target: ComputerWindowIdentity) async throws -> ComputerAXSnapshot {
        issuedSnapshots += 1
        let id = "boundary-snapshot-\(issuedSnapshots)"
        currentSnapshotID = id
        return ComputerAXSnapshot(snapshotID: id, modelText: "{\"snapshotID\":\"\(id)\"}", elementCount: 1)
    }

    func describe(snapshotID: String, elementID: String,
                  target: ComputerWindowIdentity) async throws -> ComputerElementDescription {
        guard snapshotID == currentSnapshotID else { throw ComputerUseError.staleSnapshot }
        guard elementID == "e1" else { throw ComputerUseError.unknownElement }
        return ComputerElementDescription(snapshotID: snapshotID, elementID: elementID,
            role: "AXTextField", subrole: secure ? "AXSecureTextField" : nil,
            title: secure ? "Password" : "Draft", supportedActions: [.press],
            valueIsSettable: true, isSecure: secure)
    }

    func perform(_ action: ComputerAXAction, snapshotID: String, elementID: String,
                 target: ComputerWindowIdentity) async throws {
        _ = try await describe(snapshotID: snapshotID, elementID: elementID, target: target)
        actionAttempts += 1
        try finishAction()
    }

    func setText(_ text: String, snapshotID: String, elementID: String,
                 target: ComputerWindowIdentity) async throws {
        _ = try await describe(snapshotID: snapshotID, elementID: elementID, target: target)
        textAttempts += 1
        try finishAction()
    }

    private func finishAction() throws {
        if actionShouldFail {
            actionShouldFail = false
            throw ComputerUseError.accessibilityFailed("Synthetic failed action")
        }
        currentSnapshotID = nil
    }

    func clear() async {
        if let gate = clearGate {
            clearGate = nil
            await gate.0.open()
            await gate.1.wait()
        }
        currentSnapshotID = nil
        clears += 1
    }

    func suspendNextClear(entered: ComputerAsyncLatch, release: ComputerAsyncLatch) {
        clearGate = (entered, release)
    }

    func failNextAction() { actionShouldFail = true }
    func counts() -> (actions: Int, texts: Int, clears: Int, hasSnapshot: Bool) {
        (actionAttempts, textAttempts, clears, currentSnapshotID != nil)
    }
}

/// Supplies a changing descriptor while retaining the selected authority.
/// Returning the descriptor directly also exercises the session's independent
/// refusal if a provider ever resolves a different process or window.
private actor LiveDescriptorComputerWindows: ComputerWindowProviding {
    private var current: ComputerWindowIdentity
    private var changeDuringCapture: ComputerWindowIdentity?
    private var captures: [ComputerWindowIdentity] = []

    init(target: ComputerWindowIdentity) { current = target }

    func availableWindows() async throws -> [ComputerWindowIdentity] { [current] }

    func currentTarget(for selected: ComputerWindowIdentity) async throws -> ComputerWindowIdentity {
        current
    }

    func validate(_ target: ComputerWindowIdentity) async throws {
        guard ComputerUsePolicy.matchesTargetAuthority(target, current: current),
              ComputerUsePolicy.matchesFrozenWindow(target, title: current.windowTitle, frame: current.frame),
              current.isOnScreen else { throw ComputerUseError.targetChanged }
    }

    func capture(_ target: ComputerWindowIdentity) async throws -> ComputerPreview {
        try await validate(target)
        captures.append(target)
        if let changeDuringCapture {
            current = changeDuringCapture
            self.changeDuringCapture = nil
        }
        return ComputerPreview(imageData: Data([1]), width: 100, height: 100, targetName: target.displayName)
    }

    func replace(_ target: ComputerWindowIdentity) { current = target }
    func changeOnNextCapture(to target: ComputerWindowIdentity) { changeDuringCapture = target }
    func capturedTargets() -> [ComputerWindowIdentity] { captures }
}

private actor DescriptorComputerAccessibility: ComputerAccessibilityProviding {
    private var observed: (id: String, target: ComputerWindowIdentity)?
    private var inspected: [ComputerWindowIdentity] = []
    private var effects: [ComputerWindowIdentity] = []

    func inspect(_ target: ComputerWindowIdentity) async throws -> ComputerAXSnapshot {
        inspected.append(target)
        let id = "descriptor-\(inspected.count)"
        observed = (id, target)
        return ComputerAXSnapshot(snapshotID: id, modelText: "{\"snapshotID\":\"\(id)\"}", elementCount: 1)
    }

    func describe(snapshotID: String, elementID: String,
                  target: ComputerWindowIdentity) async throws -> ComputerElementDescription {
        guard let observed, observed.id == snapshotID, observed.target == target else {
            throw ComputerUseError.staleSnapshot
        }
        guard elementID == "e1" else { throw ComputerUseError.unknownElement }
        return ComputerElementDescription(snapshotID: snapshotID, elementID: elementID,
            role: "AXTextField", subrole: nil, title: "Draft", supportedActions: [.press],
            valueIsSettable: true, isSecure: false)
    }

    func perform(_ action: ComputerAXAction, snapshotID: String, elementID: String,
                 target: ComputerWindowIdentity) async throws {
        _ = try await describe(snapshotID: snapshotID, elementID: elementID, target: target)
        effects.append(target)
        observed = nil
    }

    func setText(_ text: String, snapshotID: String, elementID: String,
                 target: ComputerWindowIdentity) async throws {
        _ = try await describe(snapshotID: snapshotID, elementID: elementID, target: target)
        effects.append(target)
        observed = nil
    }

    func clear() async { observed = nil }
    func inspectedTargets() -> [ComputerWindowIdentity] { inspected }
    func effectTargets() -> [ComputerWindowIdentity] { effects }
}

final class ComputerUseTests: XCTestCase {
    func testAccessibilityRepairHintFollowsAccessibilityPermission() {
        for screenCapture in [false, true] {
            XCTAssertTrue(ComputerPermissionState(screenCapture: screenCapture, accessibility: false).showsAccessibilityRepairHint)
            XCTAssertFalse(ComputerPermissionState(screenCapture: screenCapture, accessibility: true).showsAccessibilityRepairHint)
        }
    }

    private func target(
        bundleIdentifier: String = "com.example.notes",
        launchDate: Date? = Date(timeIntervalSince1970: 1_000),
        windowID: UInt32 = 42,
        processID: pid_t = 777,
        title: String = "Draft",
        frame: CGRect = CGRect(x: 10, y: 20, width: 1_400, height: 900),
        isOnScreen: Bool = true,
        processIdentity: ComputerAppProcessIdentity? = nil
    ) -> ComputerWindowIdentity {
        ComputerWindowIdentity(
            processID: processID,
            bundleIdentifier: bundleIdentifier,
            applicationName: "Notes",
            launchDate: launchDate,
            windowID: windowID,
            windowTitle: title,
            frame: frame,
            isOnScreen: isOnScreen,
            processIdentity: processIdentity
        )
    }

    private func kernelIdentity(
        bundleIdentifier: String = "com.example.notes",
        processID: pid_t = 777,
        seconds: UInt64 = 1_000,
        microseconds: UInt64 = 123,
        executablePath: String = "/synthetic/Notes.app/Contents/MacOS/Notes"
    ) -> ComputerAppProcessIdentity {
        ComputerAppProcessIdentity(bundleIdentifier: bundleIdentifier, processID: processID,
            startSeconds: seconds, startMicroseconds: microseconds, executablePath: executablePath)
    }

    func testTargetPolicyFailsClosedForMissingLaunchIdentityAndProtectedApps() {
        XCTAssertFalse(ComputerUsePolicy.permitsTarget(target(launchDate: nil)))
        XCTAssertFalse(ComputerUsePolicy.permitsTarget(
            target(bundleIdentifier: "com.apple.systempreferences")
        ))
        XCTAssertTrue(ComputerUsePolicy.permitsTarget(target()))
    }

    func testKernelIdentityAdmitsMissingLaunchDateWithoutWeakeningTargetRestrictions() {
        let identity = kernelIdentity()
        XCTAssertNil(target().processIdentity, "Existing date-only construction must keep its legacy meaning")
        XCTAssertTrue(ComputerUsePolicy.permitsTarget(target(launchDate: nil, processIdentity: identity)))
        XCTAssertTrue(ComputerUsePolicy.permitsTarget(target(processIdentity: identity)))
        XCTAssertFalse(ComputerUsePolicy.permitsTarget(target(launchDate: nil)))
        for rejected in [
            target(bundleIdentifier: "com.apple.systempreferences", launchDate: nil,
                processIdentity: kernelIdentity(bundleIdentifier: "com.apple.systempreferences")),
            target(launchDate: nil, windowID: 0, processIdentity: identity),
            target(launchDate: nil, frame: CGRect(x: 0, y: 0, width: 63, height: 900), processIdentity: identity),
            target(launchDate: nil, isOnScreen: false, processIdentity: identity),
        ] {
            XCTAssertFalse(ComputerUsePolicy.permitsTarget(rejected))
        }
    }

    func testMalformedPopulatedKernelIdentityCannotFallBackToLegacyDate() {
        let malformed = [
            kernelIdentity(processID: 0), kernelIdentity(processID: 778),
            kernelIdentity(bundleIdentifier: ""), kernelIdentity(bundleIdentifier: "com.example.other"),
            kernelIdentity(seconds: 0), kernelIdentity(microseconds: 1_000_000),
            kernelIdentity(executablePath: ""), kernelIdentity(executablePath: "relative/Notes"),
            kernelIdentity(executablePath: "/synthetic/Notes.app/../Replacement"),
        ]
        let dates: [Date?] = [nil, Date(timeIntervalSince1970: 1_000)]
        for identity in malformed {
            for date in dates {
                let candidate = target(launchDate: date, processIdentity: identity)
                XCTAssertFalse(ComputerUsePolicy.permitsTarget(candidate), "Malformed explicit kernel evidence cannot be ignored")
                XCTAssertFalse(ComputerUsePolicy.matchesTargetAuthority(candidate, current: candidate))
                XCTAssertFalse(ComputerUsePolicy.matchesTargetAuthority(target(), current: candidate),
                    "A legacy selection cannot accept malformed fresh evidence either")
            }
        }
    }

    func testSameKernelAuthoritySurvivesLaunchDateAppearanceDisappearanceAndChange() {
        let identity = kernelIdentity()
        let dates: [Date?] = [nil, Date(timeIntervalSince1970: 1_000), Date(timeIntervalSince1970: 2_000)]
        for selectedDate in dates {
            for currentDate in dates {
                XCTAssertTrue(ComputerUsePolicy.matchesTargetAuthority(
                    target(launchDate: selectedDate, processIdentity: identity),
                    current: target(launchDate: currentDate, title: "Draft — Edited",
                        frame: CGRect(x: 200, y: 300, width: 800, height: 600), processIdentity: identity)),
                    "Optional LaunchServices metadata is not the authority when exact kernel evidence is present")
            }
        }
    }

    func testKernelSelectedAuthorityRejectsEveryProcessAndWindowDriftWithoutDowngrade() {
        let selected = target(processIdentity: kernelIdentity())
        let changes = [
            target(processIdentity: kernelIdentity(seconds: 1_001)),
            target(processIdentity: kernelIdentity(microseconds: 124)),
            target(processIdentity: kernelIdentity(executablePath: "/synthetic/Replacement.app/Contents/MacOS/Replacement")),
            target(processID: 778, processIdentity: kernelIdentity(processID: 778)),
            target(bundleIdentifier: "com.example.other", processIdentity: kernelIdentity(bundleIdentifier: "com.example.other")),
            target(windowID: 43, processIdentity: kernelIdentity()),
            target(), target(launchDate: nil),
        ]
        for changed in changes {
            XCTAssertFalse(ComputerUsePolicy.matchesTargetAuthority(selected, current: changed),
                "The same date or descriptor cannot authorize a different kernel process or a downgrade")
        }
    }

    func testLegacyDateSelectionCanValidateFreshKernelRowOnlyWithMatchingLegacyAuthority() {
        let selected = target()
        XCTAssertTrue(ComputerUsePolicy.matchesTargetAuthority(selected,
            current: target(processIdentity: kernelIdentity())))
        XCTAssertFalse(ComputerUsePolicy.matchesTargetAuthority(selected,
            current: target(launchDate: nil, processIdentity: kernelIdentity())))
        XCTAssertFalse(ComputerUsePolicy.matchesTargetAuthority(selected,
            current: target(launchDate: Date(timeIntervalSince1970: 1_001), processIdentity: kernelIdentity())))
        XCTAssertFalse(ComputerUsePolicy.matchesTargetAuthority(
            target(processIdentity: kernelIdentity()), current: selected),
            "Backward compatibility is one-way; a kernel selection must not silently downgrade")
    }

    func testNativeProcessAdmissionRequiresSelectedKernelAndDoesNotUseLegacyFallback() {
        let identity = kernelIdentity()
        let selected = target(launchDate: nil, processIdentity: identity)
        let dates: [Date?] = [nil, Date(timeIntervalSince1970: 1_000)]
        for date in dates {
            XCTAssertTrue(ComputerUsePolicy.matchesProcessAuthority(selected,
                currentProcessIdentity: identity, currentBundleIdentifier: selected.bundleIdentifier,
                currentLaunchDate: date))
        }
        for changed in [
            nil, kernelIdentity(processID: 778), kernelIdentity(bundleIdentifier: "com.example.other"),
            kernelIdentity(seconds: 1_001), kernelIdentity(microseconds: 124),
            kernelIdentity(executablePath: "/synthetic/Replacement.app/Contents/MacOS/Replacement"),
        ] as [ComputerAppProcessIdentity?] {
            XCTAssertFalse(ComputerUsePolicy.matchesProcessAuthority(
                target(processIdentity: identity), currentProcessIdentity: changed,
                currentBundleIdentifier: selected.bundleIdentifier,
                currentLaunchDate: Date(timeIntervalSince1970: 1_000)),
                "Native capture and AX admission may not fall back to a matching date")
        }
        for bundle in [nil, "com.example.other"] as [String?] {
            XCTAssertFalse(ComputerUsePolicy.matchesProcessAuthority(selected,
                currentProcessIdentity: identity, currentBundleIdentifier: bundle, currentLaunchDate: nil))
        }
        let legacy = target()
        XCTAssertTrue(ComputerUsePolicy.matchesProcessAuthority(legacy,
            currentProcessIdentity: identity, currentBundleIdentifier: legacy.bundleIdentifier,
            currentLaunchDate: legacy.launchDate))
        XCTAssertFalse(ComputerUsePolicy.matchesProcessAuthority(legacy,
            currentProcessIdentity: identity, currentBundleIdentifier: legacy.bundleIdentifier,
            currentLaunchDate: nil))
        XCTAssertFalse(ComputerUsePolicy.matchesProcessAuthority(legacy,
            currentProcessIdentity: kernelIdentity(seconds: 0), currentBundleIdentifier: legacy.bundleIdentifier,
            currentLaunchDate: legacy.launchDate))
    }

    @MainActor
    func testKernelSessionAdmitsMissingDateAndRefusesRecycledProcessBeforeCaptureOrAX() async throws {
        let original = target(launchDate: nil, processIdentity: kernelIdentity())
        let replaced = target(launchDate: nil, processIdentity: kernelIdentity(microseconds: 124))
        let windows = LiveDescriptorComputerWindows(target: original)
        let accessibility = DescriptorComputerAccessibility()
        let session = ComputerUseSession(
            permissions: FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true)),
            windows: windows, accessibility: accessibility)
        let runID = try await lifecycleRunIDs().old
        do {
            try await session.begin(runID: runID, target: original)
            await windows.replace(replaced)
            await assertComputerError(.targetChanged) { _ = try await session.inspect(runID: runID) }
            let captured = await windows.capturedTargets()
            let inspected = await accessibility.inspectedTargets()
            XCTAssertTrue(captured.isEmpty)
            XCTAssertTrue(inspected.isEmpty)
        } catch {
            await session.end(runID: runID)
            throw error
        }
        await session.end(runID: runID)
    }

    @MainActor
    func testKernelSessionRefusesStaleActionAfterSamePIDBirthChangeWithoutEffect() async throws {
        for setsText in [false, true] {
            let original = target(launchDate: nil, processIdentity: kernelIdentity())
            let windows = LiveDescriptorComputerWindows(target: original)
            let accessibility = DescriptorComputerAccessibility()
            let session = ComputerUseSession(
                permissions: FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true)),
                windows: windows, accessibility: accessibility)
            let runID = try await lifecycleRunIDs().old
            do {
                try await session.begin(runID: runID, target: original)
                let observation = try await session.inspect(runID: runID)
                await windows.replace(target(launchDate: nil, processIdentity: kernelIdentity(microseconds: 124)))
                let proof = AgentRuntime.ComputerMutationExecutionProof()
                await assertComputerError(.targetChanged) {
                    try await AgentRuntime.ComputerMutationExecutionScope.$current.withValue(proof) {
                        try await self.performBoundaryAction(session: session, runID: runID,
                            snapshotID: observation.snapshot.snapshotID, setsText: setsText)
                    }
                }
                let effects = await accessibility.effectTargets()
                XCTAssertTrue(effects.isEmpty, "Neither action nor text may use an old kernel observation")
                XCTAssertFalse(proof.mayHaveChangedWindow, "Kernel refusal must happen before native mutation entry")
            } catch {
                await session.end(runID: runID)
                throw error
            }
            await session.end(runID: runID)
        }
    }

    @MainActor
    func testKernelSessionKeepsValidObservationWhenOnlyLaunchDateAvailabilityChanges() async throws {
        let dates: [Date?] = [nil, Date(timeIntervalSince1970: 1_000)]
        for (selectedDate, currentDate) in [(dates[0], dates[1]), (dates[1], dates[0])] {
            let identity = kernelIdentity()
            let original = target(launchDate: selectedDate, processIdentity: identity)
            let windows = LiveDescriptorComputerWindows(target: original)
            let accessibility = DescriptorComputerAccessibility()
            let session = ComputerUseSession(
                permissions: FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true)),
                windows: windows, accessibility: accessibility)
            let runID = try await lifecycleRunIDs().old
            do {
                try await session.begin(runID: runID, target: original)
                let observation = try await session.inspect(runID: runID)
                await windows.replace(target(launchDate: currentDate, processIdentity: identity))
                try await session.perform(runID: runID, action: .press,
                    snapshotID: observation.snapshot.snapshotID, elementID: "e1")
                let effects = await accessibility.effectTargets()
                XCTAssertEqual(effects, [original], "Optional launch metadata must not revoke an otherwise unchanged observation")
            } catch {
                await session.end(runID: runID)
                throw error
            }
            await session.end(runID: runID)
        }
    }

    func testPreviewBoundsBothDimensionAndPixels() {
        let size = ComputerUsePolicy.boundedPreviewSize(
            for: CGRect(x: 0, y: 0, width: 8_000, height: 5_000)
        )
        XCTAssertLessThanOrEqual(size.width, CGFloat(ComputerUsePolicy.maxPreviewDimension))
        XCTAssertLessThanOrEqual(size.height, CGFloat(ComputerUsePolicy.maxPreviewDimension))
        XCTAssertLessThanOrEqual(
            Int(size.width * size.height),
            ComputerUsePolicy.maxPreviewPixels
        )
    }

    func testFrozenWindowRequiresOriginalTitleAndBoundedGeometryDrift() {
        let selected = target()
        XCTAssertTrue(ComputerUsePolicy.matchesFrozenWindow(
            selected, title: selected.windowTitle, frame: selected.frame))
        XCTAssertTrue(ComputerUsePolicy.matchesFrozenWindow(selected, title: "Draft",
            frame: CGRect(x: 14, y: 16, width: 1_404, height: 896)))
        for changedFrame in [
            CGRect(x: 14.1, y: 20, width: 1_400, height: 900),
            CGRect(x: 10, y: 15.9, width: 1_400, height: 900),
            CGRect(x: 10, y: 20, width: 1_404.1, height: 900),
            CGRect(x: 10, y: 20, width: 1_400, height: 895.9)
        ] {
            XCTAssertFalse(ComputerUsePolicy.matchesFrozenWindow(
                selected, title: "Draft", frame: changedFrame))
        }
        XCTAssertFalse(ComputerUsePolicy.matchesFrozenWindow(
            selected, title: "Another document", frame: selected.frame))
        XCTAssertFalse(ComputerUsePolicy.matchesFrozenWindow(
            target(title: ""), title: "New document", frame: selected.frame))
    }

    func testTargetAuthorityIgnoresDescriptorButNeverProcessOrWindowIdentity() {
        let selected = target()
        XCTAssertTrue(ComputerUsePolicy.matchesTargetAuthority(selected, current: target(
            title: "Draft — Edited", frame: CGRect(x: 200, y: 300, width: 800, height: 600))))
        for changed in [
            target(processID: 778), target(bundleIdentifier: "com.example.other"),
            target(launchDate: Date(timeIntervalSince1970: 1_001)), target(windowID: 43),
            target(launchDate: nil),
        ] {
            XCTAssertFalse(ComputerUsePolicy.matchesTargetAuthority(selected, current: changed))
        }
        XCTAssertFalse(ComputerUsePolicy.matchesTargetAuthority(target(launchDate: nil), current: target(launchDate: nil)))
    }

    @MainActor
    func testFreshInspectAcceptsSameWindowMovementAndRetitleButOldActionsRefuse() async throws {
        let scenarios: [(setsText: Bool, retitle: Bool)] = [(false, false), (false, true), (true, false), (true, true)]
        for scenario in scenarios {
            let setsText = scenario.setsText
            let selected = target()
            let moved = target(frame: CGRect(x: 200, y: 300, width: 800, height: 600))
            let edited = scenario.retitle
                ? target(title: "Draft — Edited", frame: moved.frame)
                : target(frame: CGRect(x: 240, y: 350, width: 900, height: 600))
            let permissions = FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true))
            let windows = LiveDescriptorComputerWindows(target: moved)
            let accessibility = DescriptorComputerAccessibility()
            let session = ComputerUseSession(permissions: permissions, windows: windows, accessibility: accessibility)
            let runID = try await lifecycleRunIDs().old
            // Movement between selection and beginning the task must not
            // change authority or prevent the first approved inspection.
            try await session.begin(runID: runID, target: selected)
            let first = try await session.inspect(runID: runID)
            XCTAssertEqual(first.preview.targetName, moved.displayName)
            await windows.replace(edited)
            await assertComputerError(.targetChanged) {
                try await performBoundaryAction(session: session, runID: runID,
                    snapshotID: first.snapshot.snapshotID, setsText: setsText)
            }
            let beforeFresh = await accessibility.effectTargets()
            XCTAssertTrue(beforeFresh.isEmpty, "An old observation never refreshes itself to authorize an action")
            let second = try await session.inspect(runID: runID)
            XCTAssertNotEqual(first.snapshot.snapshotID, second.snapshot.snapshotID)
            XCTAssertEqual(second.preview.targetName, edited.displayName)
            try await performBoundaryAction(session: session, runID: runID,
                snapshotID: second.snapshot.snapshotID, setsText: setsText)
            let observed = await accessibility.inspectedTargets()
            let captured = await windows.capturedTargets()
            let effects = await accessibility.effectTargets()
            XCTAssertEqual(observed, [moved, edited])
            XCTAssertEqual(captured, [moved, edited])
            XCTAssertEqual(effects, [edited])
            await session.end(runID: runID)
        }
    }

    @MainActor
    func testInspectRejectsDescriptorChangeBeforePublicationThenAllowsFreshObservation() async throws {
        let selected = target()
        let moved = target(frame: CGRect(x: 200, y: 300, width: 800, height: 600))
        let windows = LiveDescriptorComputerWindows(target: selected)
        let accessibility = DescriptorComputerAccessibility()
        let session = ComputerUseSession(
            permissions: FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true)),
            windows: windows, accessibility: accessibility)
        let runID = try await lifecycleRunIDs().old
        try await session.begin(runID: runID, target: selected)
        await windows.changeOnNextCapture(to: moved)
        await assertComputerError(.targetChanged) { _ = try await session.inspect(runID: runID) }
        await assertComputerError(.staleSnapshot) {
            _ = try await session.describe(runID: runID, snapshotID: "descriptor-1", elementID: "e1")
        }
        let fresh = try await session.inspect(runID: runID)
        try await session.perform(runID: runID, action: .press,
            snapshotID: fresh.snapshot.snapshotID, elementID: "e1")
        let effects = await accessibility.effectTargets()
        XCTAssertEqual(effects, [moved])
        await session.end(runID: runID)
    }

    @MainActor
    func testFreshDescriptorCannotRebindSelectedAuthority() async throws {
        for changed in [
            target(processID: 778), target(bundleIdentifier: "com.example.other"),
            target(launchDate: Date(timeIntervalSince1970: 1_001)), target(windowID: 43),
        ] {
            let selected = target()
            let windows = LiveDescriptorComputerWindows(target: selected)
            let accessibility = DescriptorComputerAccessibility()
            let session = ComputerUseSession(
                permissions: FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true)),
                windows: windows, accessibility: accessibility)
            let runID = try await lifecycleRunIDs().old
            try await session.begin(runID: runID, target: selected)
            await windows.replace(changed)
            await assertComputerError(.targetChanged) { _ = try await session.inspect(runID: runID) }
            let inspected = await accessibility.inspectedTargets()
            let captured = await windows.capturedTargets()
            XCTAssertTrue(inspected.isEmpty)
            XCTAssertTrue(captured.isEmpty)
            await session.end(runID: runID)
        }
    }

    @MainActor
    func testResumeValidatesLiveDescriptorWithoutChangingFrozenSelection() async throws {
        let selected = target()
        let current = target(title: "Draft — Edited", frame: CGRect(x: 200, y: 300, width: 800, height: 600))
        let permissions = FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true))
        let windows = LiveDescriptorComputerWindows(target: selected)
        let fixture = try preparationFixture(permissions: permissions, windows: windows)
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        try await armFixture(fixture)
        let binding = try XCTUnwrap(AgentRuntime.ComputerTargetBinding(target: selected))
        await windows.replace(current)
        try await fixture.runtime.validateComputerUseForResume(for: fixture.thread.runtimeDescriptor, frozenTarget: binding)
        XCTAssertEqual(fixture.runtime.computerUse.target(for: fixture.thread.runtimeDescriptor), selected,
                       "Resume validates the original authority without silently selecting another window")
        XCTAssertEqual(permissions.screenRequests + permissions.accessibilityRequests, 0)
        await windows.replace(target(windowID: 43))
        await assertComputerError(.targetChanged) {
            try await fixture.runtime.validateComputerUseForResume(for: fixture.thread.runtimeDescriptor, frozenTarget: binding)
        }
        XCTAssertNil(fixture.runtime.computerUse.target(for: fixture.thread.runtimeDescriptor))
    }

    func testNonFiniteWindowGeometryCannotBeSelectedMatchedOrPreviewed() {
        for invalid in [CGFloat.nan, CGFloat.infinity, -CGFloat.infinity] {
            let frames = [
                CGRect(x: invalid, y: 20, width: 1_400, height: 900),
                CGRect(x: 10, y: invalid, width: 1_400, height: 900),
                CGRect(x: 10, y: 20, width: invalid, height: 900),
                CGRect(x: 10, y: 20, width: 1_400, height: invalid)
            ]
            for frame in frames {
                XCTAssertFalse(ComputerUsePolicy.permitsTarget(target(frame: frame)))
                XCTAssertEqual(ComputerUsePolicy.boundedPreviewSize(for: frame), .zero)
                XCTAssertFalse(ComputerUsePolicy.matchesFrozenWindow(
                    target(), title: "Draft", frame: frame))
                XCTAssertFalse(ComputerUsePolicy.matchesFrozenWindow(
                    target(frame: frame), title: "Draft", frame: target().frame))
            }
        }
    }

    func testWindowAssociationRejectsAmbiguousSiblingAndRequiresSelectedWindowID() {
        let selected = target()
        let sameAppearance = target(windowID: 43)
        XCTAssertTrue(ComputerUsePolicy.hasUniqueFrozenWindowMatch(selected, candidates: [selected]))
        XCTAssertFalse(ComputerUsePolicy.hasUniqueFrozenWindowMatch(
            selected, candidates: [selected, sameAppearance]))
        XCTAssertFalse(ComputerUsePolicy.hasUniqueFrozenWindowMatch(
            selected, candidates: [sameAppearance]))
        XCTAssertFalse(ComputerUsePolicy.hasUniqueFrozenWindowMatch(selected, candidates: []))
        let unrelated = [
            target(windowID: 43, title: "Another document"),
            target(windowID: 43, frame: CGRect(x: 30, y: 20, width: 1_400, height: 900)),
            target(windowID: 43, processID: 778),
            target(bundleIdentifier: "com.example.other", windowID: 43),
            target(windowID: 43, isOnScreen: false)
        ]
        XCTAssertTrue(ComputerUsePolicy.hasUniqueFrozenWindowMatch(
            selected, candidates: unrelated + [selected]))
    }

    func testCaptureAdmissionRejectsConcurrentSecondCapture() throws {
        var admission = ComputerCaptureAdmission()
        let first = try admission.acquire()
        XCTAssertThrowsError(try admission.acquire()) { error in
            XCTAssertEqual(error as? ComputerUseError, .operationInProgress)
        }
        admission.release(first)
        XCTAssertNoThrow(try admission.acquire())
    }

    func testCancelledStartWaitsForSingleJoinedStop() async throws {
        let startEntered = ComputerAsyncLatch()
        let allowStart = ComputerAsyncLatch()
        let stopEntered = ComputerAsyncLatch()
        let allowStop = ComputerAsyncLatch()
        let completion = ComputerAsyncLatch()
        let stream = FakeCaptureStreamLifecycle(
            startEntered: startEntered,
            allowStart: allowStart,
            stopEntered: stopEntered,
            allowStop: allowStop
        )
        let lifecycle = ComputerCaptureLifecycleOwner(stream: stream)
        let operation = Task {
            defer { Task { await completion.open() } }
            return try await withTaskCancellationHandler {
                do {
                    try await lifecycle.start()
                    try Task.checkCancellation()
                    await lifecycle.stopAndJoin()
                } catch {
                    await lifecycle.stopAndJoin()
                    throw error
                }
            } onCancel: {
                Task { await lifecycle.stopAndJoin() }
            }
        }

        await startEntered.wait()
        operation.cancel()
        await allowStart.open()
        await stopEntered.wait()
        let completedBeforeStop = await completion.isOpen()
        XCTAssertFalse(completedBeforeStop)
        await allowStop.open()

        do {
            try await operation.value
            XCTFail("Cancelled capture must throw")
        } catch is CancellationError {
            // Expected.
        }
        await completion.wait()
        let counts = await stream.counts()
        XCTAssertEqual(counts.starts, 1)
        XCTAssertEqual(counts.stops, 1)
    }

    @MainActor
    func testSessionRejectsReentrantComputerOperation() async throws {
        let permissions = FakeComputerPermissions(state: .init(
            screenCapture: true,
            accessibility: true
        ))
        let entered = ComputerAsyncLatch()
        let release = ComputerAsyncLatch()
        let windows = BlockingComputerWindows(
            target: target(),
            entered: entered,
            release: release
        )
        let session = ComputerUseSession(
            permissions: permissions,
            windows: windows,
            accessibility: FakeComputerAccessibility()
        )
        let supervisor = RunSupervisor()
        let runGate = ComputerTestGate()
        let handle = try supervisor.start(operation: { _ in await runGate.wait() })
        try await session.begin(runID: handle.id, target: target())

        let first = Task { try await session.inspect(runID: handle.id) }
        await entered.wait()
        do {
            _ = try await session.inspect(runID: handle.id)
            XCTFail("A reentrant Computer Use operation must fail busy")
        } catch {
            XCTAssertEqual(error as? ComputerUseError, .operationInProgress)
        }
        await release.open()
        _ = try await first.value

        _ = supervisor.requestCancellation(for: handle.id)
        runGate.open()
        _ = try await supervisor.wait(for: handle)
    }

    @MainActor
    func testCancelledInspectNeverPublishesLatePreview() async throws {
        let permissions = FakeComputerPermissions(state: .init(
            screenCapture: true,
            accessibility: true
        ))
        let entered = ComputerAsyncLatch()
        let release = ComputerAsyncLatch()
        let windows = BlockingComputerWindows(
            target: target(),
            entered: entered,
            release: release
        )
        let session = ComputerUseSession(
            permissions: permissions,
            windows: windows,
            accessibility: FakeComputerAccessibility()
        )
        let supervisor = RunSupervisor()
        let runGate = ComputerTestGate()
        let handle = try supervisor.start(operation: { _ in await runGate.wait() })
        try await session.begin(runID: handle.id, target: target())
        let previewRecorder = ComputerPreviewRecorder()
        let toolbox = ComputerToolbox(
            session: session,
            runID: handle.id,
            target: target(),
            requestApproval: { _, _ in true },
            onEvent: { _, _, _, _ in },
            onPreview: { _ in previewRecorder.count += 1 }
        )

        let operation = Task {
            try await toolbox.dispatch(name: "computer_inspect", arguments: [:])
        }
        await entered.wait()
        operation.cancel()
        await release.open()
        do {
            _ = try await operation.value
            XCTFail("Cancelled inspection must not return a preview")
        } catch is CancellationError {
            // Expected.
        }
        XCTAssertEqual(previewRecorder.count, 0)

        _ = supervisor.requestCancellation(for: handle.id)
        runGate.open()
        _ = try await supervisor.wait(for: handle)
    }

    @MainActor
    func testComputerApprovalCanNeverBeCachedForTask() async throws {
        let supervisor = RunSupervisor()
        let release = ComputerTestGate()
        let handle = try supervisor.start(operation: { _ in await release.wait() })
        var cache = RunScopedApprovalCache()
        cache.allow(.computerUse, for: handle.id)
        XCTAssertFalse(cache.permits(.computerUse, for: handle.id))

        let request = ApprovalRequest(
            runID: handle.id,
            scope: .computerUse,
            title: "Inspect",
            detail: "Notes",
            responder: { _ in }
        )
        XCTAssertFalse(request.allowsTaskWideApproval)
        _ = supervisor.requestCancellation(for: handle.id)
        release.open()
        _ = try await supervisor.wait(for: handle)
    }

    @MainActor
    func testPermissionPromptOnlyOccursThroughExplicitPreparation() async throws {
        let permissions = FakeComputerPermissions(state: .init(
            screenCapture: false,
            accessibility: false
        ))
        let windows = FakeComputerWindows(target: target())
        let accessibility = FakeComputerAccessibility()
        let coordinator = ComputerUseCoordinator(
            permissions: permissions,
            windows: windows,
            accessibility: accessibility
        )
        XCTAssertEqual(permissions.screenRequests, 0)
        XCTAssertEqual(permissions.accessibilityRequests, 0)
        do {
            _ = try await coordinator.requestPermissionsAndListWindows()
            XCTFail("Denied permissions must fail closed")
        } catch {
            XCTAssertEqual(error as? ComputerUseError, .permissionRequired)
        }
        XCTAssertEqual(permissions.screenRequests, 1)
        XCTAssertEqual(permissions.accessibilityRequests, 1)
    }

    @MainActor
    func testTaskAccessStatusAndSelectionNeverImplicitlyRequestPermissions() async throws {
        let permissions = FakeComputerPermissions(state: .init(screenCapture: true, accessibility: false))
        let windows = FakeComputerWindows(target: target())
        let fixture = try preparationFixture(permissions: permissions, windows: windows)
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let runtime = fixture.runtime
        XCTAssertNil(runtime.computerPreparationUnavailableReason(for: fixture.thread.runtimeDescriptor))
        XCTAssertFalse(runtime.computerUse.permissionState.isReady)
        let request = try runtime.beginComputerWindowSelection(for: fixture.thread.runtimeDescriptor)
        await assertPreparationFails {
            _ = try await runtime.listComputerWindows(for: request, thread: fixture.thread.runtimeDescriptor)
        }
        XCTAssertNil(runtime.computerUse.target(for: fixture.thread.runtimeDescriptor))
        XCTAssertEqual(permissions.screenRequests, 0)
        XCTAssertEqual(permissions.accessibilityRequests, 0)
        let listings = await windows.listingCount()
        XCTAssertEqual(listings, 0, "No window enumeration without both grants")

        _ = try runtime.requestComputerAccess(for: fixture.thread.runtimeDescriptor)
        XCTAssertEqual(permissions.screenRequests, 0, "Already granted access is not prompted again")
        XCTAssertEqual(permissions.accessibilityRequests, 1)
        XCTAssertNil(runtime.computerUse.target(for: fixture.thread.runtimeDescriptor), "Request Access must never select a window")
    }

    @MainActor
    func testTaskAccessArmRequiresListedValidatedExplicitWindowForExactChat() async throws {
        let permissions = FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true))
        let windows = FakeComputerWindows(target: target())
        let candidates = [target(bundleIdentifier: "com.apple.systempreferences")]
            + (1...205).map { target(windowID: UInt32($0)) }
        await windows.replaceCandidates(candidates)
        let fixture = try preparationFixture(permissions: permissions, windows: windows)
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let runtime = fixture.runtime
        let request = try runtime.beginComputerWindowSelection(for: fixture.thread.runtimeDescriptor)
        let listed = try await runtime.listComputerWindows(for: request, thread: fixture.thread.runtimeDescriptor)
        XCTAssertEqual(listed.count, ComputerUsePolicy.maxWindowCandidates)
        XCTAssertTrue(listed.allSatisfy { ComputerUsePolicy.permitsTarget($0) })
        XCTAssertNil(runtime.computerUse.target(for: fixture.thread.runtimeDescriptor))
        let selected = try XCTUnwrap(listed.first)
        XCTAssertThrowsError(try runtime.computerUse.commitSelection(
            selected, for: request, currentContext: request.context, thread: fixture.thread.runtimeDescriptor
        ), "A caller cannot skip live window validation")
        await assertPreparationFails {
            try await runtime.armComputerTarget(self.target(windowID: 999), preparation: request, for: fixture.thread.runtimeDescriptor)
        }
        let other = try fixture.store.createThread(mode: .local)
        other.agentMode = true
        other.projectContextEnabled = true
        other.projectPath = fixture.workspace.path
        other.workspaceAccessMode = fixture.thread.workspaceAccessMode
        await assertPreparationFails {
            try await runtime.armComputerTarget(selected, preparation: request, for: other.runtimeDescriptor)
        }
        fixture.thread.contextTokens = 123
        try await runtime.armComputerTarget(selected, preparation: request, for: fixture.thread.runtimeDescriptor)
        XCTAssertEqual(runtime.computerUse.target(for: fixture.thread.runtimeDescriptor), selected)
        XCTAssertNil(runtime.computerUse.target(for: other.runtimeDescriptor))
        XCTAssertEqual(fixture.thread.contextTokens, 0)
        let validations = await windows.validationCount()
        XCTAssertEqual(validations, 1)
        XCTAssertEqual(permissions.screenRequests + permissions.accessibilityRequests, 0)
    }

    @MainActor
    func testDismissingPreparationPreservesArmedWindowAndRejectsStaleTicket() async throws {
        let permissions = FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true))
        let fixture = try preparationFixture(permissions: permissions, windows: FakeComputerWindows(target: target()))
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let runtime = fixture.runtime
        try await armFixture(fixture)
        let old = try runtime.beginComputerWindowSelection(for: fixture.thread.runtimeDescriptor)
        let current = try runtime.beginComputerWindowSelection(for: fixture.thread.runtimeDescriptor)
        runtime.computerUse.cancelPreparation(old)
        _ = try await runtime.listComputerWindows(for: current, thread: fixture.thread.runtimeDescriptor)
        runtime.computerUse.cancelPreparation(current)
        await assertPreparationFails {
            try await runtime.armComputerTarget(self.target(), preparation: current, for: fixture.thread.runtimeDescriptor)
        }
        XCTAssertEqual(runtime.computerUse.target(for: fixture.thread.runtimeDescriptor), target(), "Popover dismissal is not Disarm")
        try runtime.disarmComputerUse(for: fixture.thread.runtimeDescriptor)
        XCTAssertNil(runtime.computerUse.target(for: fixture.thread.runtimeDescriptor))
    }

    @MainActor
    func testCancelledWindowListingCannotPublishLateCandidates() async throws {
        let entered = ComputerAsyncLatch(), release = ComputerAsyncLatch()
        let windows = BlockingComputerPreparationWindows(target: target(), stage: .listing,
                                                         entered: entered, release: release)
        let fixture = try preparationFixture(
            permissions: FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true)), windows: windows
        )
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let request = try fixture.runtime.beginComputerWindowSelection(for: fixture.thread.runtimeDescriptor)
        let listing = Task { try await fixture.runtime.listComputerWindows(for: request, thread: fixture.thread.runtimeDescriptor) }
        await entered.wait()
        fixture.runtime.computerUse.cancelPreparation(request)
        await release.open()
        await assertPreparationFails { _ = try await listing.value }
        XCTAssertNil(fixture.runtime.computerUse.target(for: fixture.thread.runtimeDescriptor))
    }

    @MainActor
    func testLateWindowValidationRejectsChangedModelWorkspaceModeAndInterveningRun() async throws {
        for change in ["model", "rootIdentity", "mode", "completedRun", "cancel"] {
            let entered = ComputerAsyncLatch(), release = ComputerAsyncLatch()
            let windows = BlockingComputerPreparationWindows(target: target(), stage: .validation,
                                                             entered: entered, release: release)
            let fixture = try preparationFixture(
                permissions: FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true)), windows: windows
            )
            defer { try? FileManager.default.removeItem(at: fixture.root) }
            let request = try fixture.runtime.beginComputerWindowSelection(for: fixture.thread.runtimeDescriptor)
            _ = try await fixture.runtime.listComputerWindows(for: request, thread: fixture.thread.runtimeDescriptor)
            let arming = Task {
                try await fixture.runtime.armComputerTarget(self.target(), preparation: request, for: fixture.thread.runtimeDescriptor)
            }
            addTeardownBlock { @MainActor in
                fixture.runtime.computerUse.cancelPreparation(request)
                await release.open()
                arming.cancel()
                _ = await arming.result
                try await fixture.runtime.unload()
            }
            await entered.wait()
            switch change {
            case "model":
                fixture.runtime.engine._installLoadedMetadataForTesting(
                    preparationModel(name: "replacement"), tokensPerSecond: 1, simulatesLoadedContainer: true
                )
            case "rootIdentity":
                // Retain the original directory under its own synthetic parent,
                // then create a different inode at the identical selected path.
                let old = fixture.root.appendingPathComponent("retired")
                try FileManager.default.moveItem(at: fixture.workspace, to: old)
                try FileManager.default.createDirectory(at: fixture.workspace, withIntermediateDirectories: false)
            case "mode":
                fixture.thread.workspaceAccessMode = .trustReads
            case "completedRun":
                let run = try fixture.runtime.startRun(operation: { _ in })
                _ = try await fixture.runtime.wait(for: run)
                XCTAssertTrue(fixture.runtime.canStartMemorySave, "A finished intervening run still expires the ticket")
            default:
                arming.cancel()
            }
            await release.open()
            await assertPreparationFails { try await arming.value }
            XCTAssertNil(fixture.runtime.computerUse.target(for: fixture.thread.runtimeDescriptor), change)
        }
    }

    @MainActor
    func testPermissionRevocationDuringWindowValidationNeverArms() async throws {
        let entered = ComputerAsyncLatch(), release = ComputerAsyncLatch()
        let permissions = FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true))
        let windows = BlockingComputerPreparationWindows(target: target(), stage: .validation,
                                                         entered: entered, release: release)
        let fixture = try preparationFixture(permissions: permissions, windows: windows)
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let request = try fixture.runtime.beginComputerWindowSelection(for: fixture.thread.runtimeDescriptor)
        _ = try await fixture.runtime.listComputerWindows(for: request, thread: fixture.thread.runtimeDescriptor)
        let arming = Task { try await fixture.runtime.armComputerTarget(self.target(), preparation: request, for: fixture.thread.runtimeDescriptor) }
        await entered.wait()
        permissions.state = .init(screenCapture: true, accessibility: false)
        await release.open()
        await assertPreparationFails { try await arming.value }
        XCTAssertNil(fixture.runtime.computerUse.target(for: fixture.thread.runtimeDescriptor))
    }

    @MainActor
    func testArmedTargetAndPreviewFailClosedAfterSamePathRootReplacement() async throws {
        let fixture = try preparationFixture(
            permissions: FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true)),
            windows: FakeComputerWindows(target: target())
        )
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        try await armFixture(fixture)
        fixture.runtime.computerUse.publish(
            ComputerPreview(imageData: Data([1]), width: 1, height: 1, targetName: "Synthetic"), for: fixture.thread.runtimeDescriptor
        )
        XCTAssertNotNil(fixture.runtime.computerUse.preview(for: fixture.thread.runtimeDescriptor))
        try FileManager.default.moveItem(at: fixture.workspace, to: fixture.root.appendingPathComponent("retired"))
        try FileManager.default.createDirectory(at: fixture.workspace, withIntermediateDirectories: false)
        XCTAssertNil(fixture.runtime.computerUse.target(for: fixture.thread.runtimeDescriptor))
        XCTAssertNil(fixture.runtime.computerUse.preview(for: fixture.thread.runtimeDescriptor))
    }

    @MainActor
    func testSelectedComputerWindowRetainsReadyModelPastOldIdleDeadline() async throws {
        let permissions = FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true))
        let fixture = try preparationFixture(permissions: permissions, windows: FakeComputerWindows(target: target()))
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let oldActivity = Date(timeIntervalSince1970: 1_000)
        fixture.runtime.noteModelActivity(at: oldActivity)
        try await armFixture(fixture)
        // Even a later activity update cannot install an idle deadline while
        // the user prepares a task against the explicitly selected window.
        fixture.runtime.noteModelActivity(at: oldActivity)
        let unloaded = await fixture.runtime.unloadModelIfIdle(now: oldActivity.addingTimeInterval(24 * 60 * 60))
        XCTAssertFalse(unloaded)
        XCTAssertTrue(fixture.runtime.engine.isModelLoaded)
        XCTAssertEqual(fixture.runtime.computerUse.target(for: fixture.thread.runtimeDescriptor), target())
        XCTAssertNil(fixture.runtime.computerPreparationUnavailableReason(for: fixture.thread.runtimeDescriptor))
        XCTAssertNil(fixture.runtime.lastAutomaticUnloadAt)
        XCTAssertFalse(fixture.runtime.hasAgentContinuityLease, "The selected-window lease is independent of a running/saved Agent task")
        XCTAssertEqual(permissions.screenRequests + permissions.accessibilityRequests, 0)
        try await fixture.runtime.unload()
    }

    @MainActor
    func testAgentModeAndUnselectedWindowPickerKeepOrdinaryIdleUnload() async throws {
        let fixture = try preparationFixture(
            permissions: FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true)),
            windows: FakeComputerWindows(target: target()))
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        XCTAssertTrue(fixture.thread.agentMode)
        let request = try fixture.runtime.beginComputerWindowSelection(for: fixture.thread.runtimeDescriptor)
        _ = try await fixture.runtime.listComputerWindows(for: request, thread: fixture.thread.runtimeDescriptor)
        let oldActivity = Date(timeIntervalSince1970: 1_000)
        fixture.runtime.noteModelActivity(at: oldActivity)
        let unloaded = await fixture.runtime.unloadModelIfIdle(now: oldActivity.addingTimeInterval(120))
        XCTAssertTrue(unloaded)
        XCTAssertFalse(fixture.runtime.engine.isModelLoaded)
        XCTAssertNil(fixture.runtime.computerUse.target(for: fixture.thread.runtimeDescriptor))
    }

    @MainActor
    func testComputerDisarmRestartsFullIdleIntervalAndManualUnloadStillClearsSelection() async throws {
        for manualUnload in [false, true] {
            let fixture = try preparationFixture(
                permissions: FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true)),
                windows: FakeComputerWindows(target: target()))
            defer { try? FileManager.default.removeItem(at: fixture.root) }
            fixture.runtime.noteModelActivity(at: Date(timeIntervalSince1970: 1_000))
            try await armFixture(fixture)
            if manualUnload {
                try await fixture.runtime.unload()
                XCTAssertFalse(fixture.runtime.engine.isModelLoaded)
                XCTAssertNil(fixture.runtime.computerUse.target(for: fixture.thread.runtimeDescriptor))
                XCTAssertNil(fixture.runtime.lastAutomaticUnloadAt)
            } else {
                let releasedAt = Date()
                // Some mode controls disarm the coordinator directly. The
                // shared selection callback must release that lease too.
                fixture.runtime.computerUse.disarm(for: fixture.thread.runtimeDescriptor)
                let early = await fixture.runtime.unloadModelIfIdle(now: releasedAt.addingTimeInterval(119))
                XCTAssertFalse(early, "The old model-load clock must not unload immediately after Disarm")
                XCTAssertTrue(fixture.runtime.engine.isModelLoaded)
                XCTAssertNil(fixture.runtime.computerUse.target(for: fixture.thread.runtimeDescriptor))
                let expired = await fixture.runtime.unloadModelIfIdle(now: releasedAt.addingTimeInterval(121))
                XCTAssertTrue(expired)
            }
        }
    }

    @MainActor
    func testComputerIdleRetentionRevokesForGrantModelOrThreadContextChanges() async throws {
        for change in ["screen", "accessibility", "model", "folder", "agent", "accessMode"] {
            let permissions = FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true))
            let fixture = try preparationFixture(permissions: permissions, windows: FakeComputerWindows(target: target()))
            defer { try? FileManager.default.removeItem(at: fixture.root) }
            try await armFixture(fixture)
            switch change {
            case "screen": permissions.state = .init(screenCapture: false, accessibility: true)
            case "accessibility": permissions.state = .init(screenCapture: true, accessibility: false)
            case "model": fixture.runtime.engine._installLoadedMetadataForTesting(
                preparationModel(name: "different"), tokensPerSecond: 1, simulatesLoadedContainer: true)
            case "folder": fixture.thread.projectContextEnabled = false
            case "agent": fixture.thread.agentMode = false
            default: fixture.thread.workspaceAccessMode = .fullAccessInFolder
            }
            let releasedAt = Date(timeIntervalSince1970: 100_000)
            let atRevocation = await fixture.runtime.unloadModelIfIdle(now: releasedAt)
            XCTAssertFalse(atRevocation)
            XCTAssertNil(fixture.runtime.computerUse.selectedTarget, change)
            XCTAssertNil(fixture.runtime.computerUse.preview, change)
            let early = await fixture.runtime.unloadModelIfIdle(now: releasedAt.addingTimeInterval(119))
            XCTAssertFalse(early, change)
            let expired = await fixture.runtime.unloadModelIfIdle(now: releasedAt.addingTimeInterval(121))
            XCTAssertTrue(expired, change)
            XCTAssertEqual(permissions.screenRequests + permissions.accessibilityRequests, 0)
        }
    }

    @MainActor
    func testSelectingComputerWindowCancelsAlreadyRequestedIdleUnload() async throws {
        let fixture = try preparationFixture(
            permissions: FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true)),
            windows: FakeComputerWindows(target: target()))
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let oldActivity = Date(timeIntervalSince1970: 1_000)
        fixture.runtime.noteModelActivity(at: oldActivity)
        let pending = Task { @MainActor in
            await fixture.runtime._unloadModelIfIdleForTesting(
                now: oldActivity.addingTimeInterval(24 * 60 * 60), revalidationDelay: .milliseconds(75))
        }
        for _ in 0..<100 where !fixture.runtime.lifecycleTrace.contains(where: { $0.idleUnloadDecision == .requested }) {
            await Task.yield()
        }
        XCTAssertTrue(fixture.runtime.lifecycleTrace.contains { $0.idleUnloadDecision == .requested })
        try await armFixture(fixture)
        let unloaded = await pending.value
        XCTAssertFalse(unloaded)
        XCTAssertTrue(fixture.runtime.engine.isModelLoaded)
        XCTAssertEqual(fixture.runtime.computerUse.target(for: fixture.thread.runtimeDescriptor), target())
        XCTAssertTrue(fixture.runtime.lifecycleTrace.contains {
            $0.idleUnloadDecision == .cancelled && $0.reason == "computerSelectionChanged"
        })
        XCTAssertFalse(fixture.runtime.lifecycleTrace.contains { $0.idleUnloadDecision == .executed })
        try await fixture.runtime.unload()
    }

    @MainActor
    func testPausedTaskCanExplicitlyReselectButActiveAndCleanupCannotChangeTarget() async throws {
        let fixture = try preparationFixture(
            permissions: FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true)),
            windows: FakeComputerWindows(target: target())
        )
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let record = AgentRunRecord(kind: "agent", goal: "Synthetic paused Computer task", status: .pausedByUser, thread: fixture.thread)
        fixture.thread.runRecords.append(record)
        XCTAssertNil(fixture.runtime.computerPreparationUnavailableReason(for: fixture.thread.runtimeDescriptor))
        XCTAssertNil(fixture.runtime.computerUse.target(for: fixture.thread.runtimeDescriptor), "A paused record never arms automatically")
        try await armFixture(fixture)
        let release = ComputerTestGate(), cleanupEntered = ComputerTestGate(), finishCleanup = ComputerTestGate()
        let handle = try fixture.runtime.startRun(operation: { _ in await release.wait() }, cleanup: { _, _ in
            cleanupEntered.open()
            await finishCleanup.wait()
        })
        XCTAssertNotNil(fixture.runtime.computerPreparationUnavailableReason(for: fixture.thread.runtimeDescriptor))
        XCTAssertThrowsError(try fixture.runtime.beginComputerWindowSelection(for: fixture.thread.runtimeDescriptor))
        XCTAssertThrowsError(try fixture.runtime.disarmComputerUse(for: fixture.thread.runtimeDescriptor))
        XCTAssertEqual(fixture.runtime.computerUse.target(for: fixture.thread.runtimeDescriptor), target())
        release.open()
        await cleanupEntered.wait()
        XCTAssertThrowsError(try fixture.runtime.beginComputerWindowSelection(for: fixture.thread.runtimeDescriptor))
        XCTAssertThrowsError(try fixture.runtime.disarmComputerUse(for: fixture.thread.runtimeDescriptor))
        finishCleanup.open()
        _ = try await fixture.runtime.wait(for: handle)
        try fixture.runtime.disarmComputerUse(for: fixture.thread.runtimeDescriptor)
        try await armFixture(fixture)
        XCTAssertEqual(fixture.runtime.computerUse.target(for: fixture.thread.runtimeDescriptor), target())
    }

    @MainActor
    func testUnloadClearsArmedSelectionPreviewAndPendingPreparation() async throws {
        let permissions = FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true))
        let fixture = try preparationFixture(permissions: permissions, windows: FakeComputerWindows(target: target()))
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        try await armFixture(fixture)
        fixture.runtime.computerUse.publish(
            ComputerPreview(imageData: Data([1]), width: 1, height: 1, targetName: "Synthetic"), for: fixture.thread.runtimeDescriptor
        )
        let request = try fixture.runtime.beginComputerWindowSelection(for: fixture.thread.runtimeDescriptor)
        try await fixture.runtime.unload()
        XCTAssertNil(fixture.runtime.computerUse.selectedTarget)
        XCTAssertNil(fixture.runtime.computerUse.preview)
        XCTAssertFalse(fixture.runtime.engine.isModelLoaded)
        await assertPreparationFails { _ = try await fixture.runtime.computerUse.listWindows(for: request) }
        XCTAssertEqual(permissions.screenRequests + permissions.accessibilityRequests, 0)
    }

    @MainActor
    func testTaskAccessAvailabilityRequiresLoadedToolModelAgentAndWorkspace() throws {
        let permissions = FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true))
        let fixture = try preparationFixture(permissions: permissions, windows: FakeComputerWindows(target: target()))
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        fixture.thread.agentMode = false
        XCTAssertThrowsError(try fixture.runtime.beginComputerWindowSelection(for: fixture.thread.runtimeDescriptor))
        XCTAssertThrowsError(try fixture.runtime.requestComputerAccess(for: fixture.thread.runtimeDescriptor))
        fixture.thread.agentMode = true
        fixture.thread.projectPath = nil
        XCTAssertThrowsError(try fixture.runtime.beginComputerWindowSelection(for: fixture.thread.runtimeDescriptor))
        fixture.thread.projectPath = fixture.workspace.path
        fixture.runtime.engine._installLoadedMetadataForTesting(
            preparationModel(name: "unknown-tools", tools: .unknown), tokensPerSecond: 1, simulatesLoadedContainer: true
        )
        XCTAssertThrowsError(try fixture.runtime.beginComputerWindowSelection(for: fixture.thread.runtimeDescriptor))
        fixture.runtime.engine._installLoadedMetadataForTesting(
            preparationModel(name: "not-loaded"), tokensPerSecond: 1, simulatesLoadedContainer: false
        )
        XCTAssertThrowsError(try fixture.runtime.beginComputerWindowSelection(for: fixture.thread.runtimeDescriptor))
        XCTAssertEqual(permissions.screenRequests + permissions.accessibilityRequests, 0)
    }

    private struct PreparationFixture {
        let root: URL
        let workspace: URL
        let store: ChatStore
        let runtime: RuntimeCoordinator
        let thread: ChatThread
    }

    @MainActor
    private func preparationFixture(permissions: FakeComputerPermissions,
                                    windows: any ComputerWindowProviding) throws -> PreparationFixture {
        let root = TestFixtureDirectory.root.appendingPathComponent("LLMiniComputerPreparation-\(UUID().uuidString)", isDirectory: true)
        let workspace = root.appendingPathComponent("workspace", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        let store = try ChatStore(unavailableReason: "Explicit RAM-only Computer preparation fixture")
        let thread = try store.createThread(mode: .local)
        thread.projectPath = workspace.path
        thread.projectContextEnabled = true
        thread.agentMode = true
        thread.workspaceAccessMode = .askEveryTime
        try store.saveLocalChanges()
        // This fixture represents an already selected folder. Display-only
        // availability now consumes its published admission snapshot.
        let selectedFolder = ProjectFolderSelection.status(workspace.path, publishesPresentation: false)
        _ = try XCTUnwrap(selectedFolder.path)
        ProjectFolderPresentation.shared.replaceFromAdmission(workspace.path, status: selectedFolder)
        let engine = LLMEngine()
        engine._installLoadedMetadataForTesting(preparationModel(), tokensPerSecond: 1, simulatesLoadedContainer: true)
        let coordinator = ComputerUseCoordinator(permissions: permissions, windows: windows, accessibility: FakeComputerAccessibility())
        let runtime = RuntimeCoordinator(
            engine: engine, runSupervisor: RunSupervisor(), memoryStore: PersistentMemoryStore(), computerUse: coordinator
        )
        runtime.chatAccess = store.persistence
        return PreparationFixture(root: root, workspace: workspace, store: store, runtime: runtime, thread: thread)
    }

    private func preparationModel(name: String = "fixture", tools: ModelCapabilityState = .declared) -> DiscoveredModel {
        DiscoveredModel(name: "Computer preparation \(name)", inspection: .init(
            canonicalURL: URL(fileURLWithPath: "/tmp/llmini-computer-preparation-\(name)"),
            format: .mlxSafetensors, architecture: "qwen3_5", kind: .llm,
            capabilities: .init(toolCalling: tools), weightLayout: .single("model.safetensors"),
            sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true
        ))
    }

    @MainActor
    private func armFixture(_ fixture: PreparationFixture) async throws {
        let request = try fixture.runtime.beginComputerWindowSelection(for: fixture.thread.runtimeDescriptor)
        let candidates = try await fixture.runtime.listComputerWindows(for: request, thread: fixture.thread.runtimeDescriptor)
        let selected = try XCTUnwrap(candidates.first)
        try await fixture.runtime.armComputerTarget(selected, preparation: request, for: fixture.thread.runtimeDescriptor)
    }

    @MainActor
    private func assertPreparationFails(file: StaticString = #filePath, line: UInt = #line,
                                        _ operation: () async throws -> Void) async {
        do {
            try await operation()
            XCTFail("Changed, denied or cancelled preparation must fail closed", file: file, line: line)
        } catch {
            XCTAssertTrue(error is ComputerPreparationError || error is ComputerUseError || error is CancellationError,
                          "Unexpected preparation failure: \(error)", file: file, line: line)
        }
    }

    @MainActor
    func testSessionFencesWrongAndFinishedRunIDs() async throws {
        let permissions = FakeComputerPermissions(state: .init(
            screenCapture: true,
            accessibility: true
        ))
        let windows = FakeComputerWindows(target: target())
        let accessibility = FakeComputerAccessibility()
        let session = ComputerUseSession(
            permissions: permissions,
            windows: windows,
            accessibility: accessibility
        )
        let supervisor = RunSupervisor()
        let firstGate = ComputerTestGate()
        let first = try supervisor.start(operation: { _ in await firstGate.wait() })
        try await session.begin(runID: first.id, target: target())

        let secondID = try await makeCompletedRunID(supervisor: supervisor, active: first, gate: firstGate)
        do {
            _ = try await session.inspect(runID: secondID)
            XCTFail("Another run id must not access the armed target")
        } catch {
            XCTAssertEqual(error as? ComputerUseError, .noActiveRun)
        }
        await session.end(runID: first.id)
        do {
            _ = try await session.inspect(runID: first.id)
            XCTFail("Finished run must not retain Computer Use")
        } catch {
            XCTAssertEqual(error as? ComputerUseError, .noActiveRun)
        }
    }

    @MainActor
    func testToolboxRequestsFreshApprovalForInspectAndAction() async throws {
        let permissions = FakeComputerPermissions(state: .init(
            screenCapture: true,
            accessibility: true
        ))
        let windows = FakeComputerWindows(target: target())
        let accessibility = FakeComputerAccessibility()
        let session = ComputerUseSession(
            permissions: permissions,
            windows: windows,
            accessibility: accessibility
        )
        let supervisor = RunSupervisor()
        let gate = ComputerTestGate()
        let handle = try supervisor.start(operation: { _ in await gate.wait() })
        try await session.begin(runID: handle.id, target: target())
        let approvals = ComputerApprovalRecorder()
        let toolbox = ComputerToolbox(
            session: session,
            runID: handle.id,
            target: target(),
            requestApproval: { title, _ in
                approvals.titles.append(title)
                return true
            },
            onEvent: { _, _, _, _ in },
            onPreview: { _ in }
        )

        _ = try await toolbox.dispatch(name: "computer_inspect", arguments: [:])
        _ = try await toolbox.dispatch(name: "computer_perform_action", arguments: [
            "snapshot_id": .string("snapshot-1"),
            "element_id": .string("e1"),
            "action": .string("press"),
        ])
        XCTAssertEqual(approvals.titles.count, 2)
        let recordedActions = await accessibility.recordedActions()
        XCTAssertEqual(recordedActions, [.press])
        let validationCount = await windows.validationCount()
        XCTAssertGreaterThanOrEqual(validationCount, 3)

        _ = supervisor.requestCancellation(for: handle.id)
        gate.open()
        _ = try await supervisor.wait(for: handle)
    }

    @MainActor
    func testSecureTextIsRejectedBeforeApproval() async throws {
        let permissions = FakeComputerPermissions(state: .init(
            screenCapture: true,
            accessibility: true
        ))
        let windows = FakeComputerWindows(target: target())
        let accessibility = FakeComputerAccessibility()
        await accessibility.replaceElement(ComputerElementDescription(
            snapshotID: "snapshot-1",
            elementID: "e1",
            role: "AXTextField",
            subrole: "AXSecureTextField",
            title: "Password",
            supportedActions: [],
            valueIsSettable: true,
            isSecure: true
        ))
        let session = ComputerUseSession(
            permissions: permissions,
            windows: windows,
            accessibility: accessibility
        )
        let supervisor = RunSupervisor()
        let gate = ComputerTestGate()
        let handle = try supervisor.start(operation: { _ in await gate.wait() })
        try await session.begin(runID: handle.id, target: target())
        _ = try await session.inspect(runID: handle.id)
        let approvals = ComputerApprovalRecorder()
        let toolbox = ComputerToolbox(
            session: session,
            runID: handle.id,
            target: target(),
            requestApproval: { title, _ in
                approvals.titles.append(title)
                return true
            },
            onEvent: { _, _, _, _ in },
            onPreview: { _ in }
        )
        let result = try await toolbox.dispatch(name: "computer_set_text", arguments: [
            "snapshot_id": .string("snapshot-1"),
            "element_id": .string("e1"),
            "text": .string("secret"),
        ])
        XCTAssertEqual(result, "Error: secure fields are unavailable")
        XCTAssertTrue(approvals.titles.isEmpty)
        _ = supervisor.requestCancellation(for: handle.id)
        gate.open()
        _ = try await supervisor.wait(for: handle)
    }

    @MainActor
    func testPermissionRevocationFailsBeforeCapture() async throws {
        let permissions = FakeComputerPermissions(state: .init(
            screenCapture: true,
            accessibility: true
        ))
        let windows = FakeComputerWindows(target: target())
        let accessibility = FakeComputerAccessibility()
        let session = ComputerUseSession(
            permissions: permissions,
            windows: windows,
            accessibility: accessibility
        )
        let supervisor = RunSupervisor()
        let gate = ComputerTestGate()
        let handle = try supervisor.start(operation: { _ in await gate.wait() })
        try await session.begin(runID: handle.id, target: target())
        permissions.state = .init(screenCapture: false, accessibility: true)
        do {
            _ = try await session.inspect(runID: handle.id)
            XCTFail("Revoked Screen Recording permission must fail closed")
        } catch {
            XCTAssertEqual(error as? ComputerUseError, .permissionRequired)
        }
        let captureCount = await windows.captureCount()
        XCTAssertEqual(captureCount, 0)
        _ = supervisor.requestCancellation(for: handle.id)
        gate.open()
        _ = try await supervisor.wait(for: handle)
    }

    @MainActor
    func testPermissionRevocationDuringActionValidationNeverReachesAccessibility() async throws {
        for setsText in [false, true] {
            for revokeScreen in [false, true] {
                let permissions = FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true))
                let windows = BoundaryComputerWindows(target: target())
                let accessibility = StatefulComputerAccessibility()
                try await withBoundarySession(permissions: permissions, windows: windows,
                                               accessibility: accessibility) { session, runID in
                    let first = try await session.inspect(runID: runID)
                    let entered = ComputerAsyncLatch()
                    let release = ComputerAsyncLatch()
                    await windows.suspendNextValidation(entered: entered, release: release)
                    let operation = Task {
                        try await self.performBoundaryAction(session: session, runID: runID,
                            snapshotID: first.snapshot.snapshotID, setsText: setsText)
                    }
                    await entered.wait()
                    permissions.state = .init(screenCapture: !revokeScreen, accessibility: revokeScreen)
                    await release.open()
                    await self.assertComputerError(.permissionRequired) { try await operation.value }
                    let deniedCounts = await accessibility.counts()
                    XCTAssertEqual(deniedCounts.actions + deniedCounts.texts, 0)
                    XCTAssertFalse(deniedCounts.hasSnapshot)
                    permissions.state = .init(screenCapture: true, accessibility: true)
                    await self.assertComputerError(.staleSnapshot) {
                        _ = try await session.describe(runID: runID,
                            snapshotID: first.snapshot.snapshotID, elementID: "e1")
                    }
                    let fresh = try await session.inspect(runID: runID)
                    try await self.performBoundaryAction(session: session, runID: runID,
                        snapshotID: fresh.snapshot.snapshotID, setsText: setsText)
                    let recoveredCounts = await accessibility.counts()
                    XCTAssertEqual(recoveredCounts.actions + recoveredCounts.texts, 1)
                }
            }
        }
    }

    @MainActor
    func testPermissionRevocationDuringInspectClearsRegistryAndNeverPublishesPreview() async throws {
        for revokeScreen in [false, true] {
            let permissions = FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true))
            let windows = BoundaryComputerWindows(target: target())
            let accessibility = StatefulComputerAccessibility()
            try await withBoundarySession(permissions: permissions, windows: windows,
                                           accessibility: accessibility) { session, runID in
                _ = try await session.inspect(runID: runID)
                let entered = ComputerAsyncLatch()
                let release = ComputerAsyncLatch()
                await windows.suspendNextCapture(entered: entered, release: release)
                let previews = ComputerPreviewRecorder()
                let toolbox = ComputerToolbox(session: session, runID: runID, target: self.target(),
                    requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in },
                    onPreview: { _ in previews.count += 1 })
                let operation = Task { try await toolbox.typedDispatch(name: "computer_inspect", arguments: [:]) }
                await entered.wait()
                permissions.state = .init(screenCapture: !revokeScreen, accessibility: revokeScreen)
                await release.open()
                let outcome = try await operation.value
                XCTAssertEqual(outcome.kind, .failed)
                XCTAssertEqual(previews.count, 0)
                let counts = await accessibility.counts()
                XCTAssertFalse(counts.hasSnapshot)
                XCTAssertGreaterThan(counts.clears, 1)
                permissions.state = .init(screenCapture: true, accessibility: true)
                let fresh = try await session.inspect(runID: runID)
                _ = try await session.describe(runID: runID, snapshotID: fresh.snapshot.snapshotID, elementID: "e1")
            }
        }
    }

    @MainActor
    func testFailedCaptureInvalidatesAccessibilityRegistryUntilAnotherInspection() async throws {
        let permissions = FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true))
        let windows = BoundaryComputerWindows(target: target())
        let accessibility = StatefulComputerAccessibility()
        try await withBoundarySession(permissions: permissions, windows: windows,
                                       accessibility: accessibility) { session, runID in
            let previous = try await session.inspect(runID: runID)
            await windows.failNextCapture()
            await self.assertComputerError(.captureFailed("Synthetic failed capture")) {
                _ = try await session.inspect(runID: runID)
            }
            let counts = await accessibility.counts()
            XCTAssertFalse(counts.hasSnapshot, "Neither the old nor a partially refreshed AX registry is usable")
            await self.assertComputerError(.staleSnapshot) {
                _ = try await session.describe(runID: runID, snapshotID: previous.snapshot.snapshotID, elementID: "e1")
            }
            let fresh = try await session.inspect(runID: runID)
            _ = try await session.describe(runID: runID, snapshotID: fresh.snapshot.snapshotID, elementID: "e1")
        }
    }

    @MainActor
    func testFailedActionOrTextInvalidatesSnapshotBeforeAnotherAttempt() async throws {
        for setsText in [false, true] {
            let permissions = FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true))
            let windows = BoundaryComputerWindows(target: target())
            let accessibility = StatefulComputerAccessibility()
            try await withBoundarySession(permissions: permissions, windows: windows,
                                           accessibility: accessibility) { session, runID in
                let first = try await session.inspect(runID: runID)
                await accessibility.failNextAction()
                await self.assertComputerError(.accessibilityFailed("Synthetic failed action")) {
                    try await self.performBoundaryAction(session: session, runID: runID,
                        snapshotID: first.snapshot.snapshotID, setsText: setsText)
                }
                let failedCounts = await accessibility.counts()
                XCTAssertEqual(failedCounts.actions + failedCounts.texts, 1)
                XCTAssertFalse(failedCounts.hasSnapshot)
                await self.assertComputerError(.staleSnapshot) {
                    try await self.performBoundaryAction(session: session, runID: runID,
                        snapshotID: first.snapshot.snapshotID, setsText: setsText)
                }
                let staleCounts = await accessibility.counts()
                XCTAssertEqual(staleCounts.actions + staleCounts.texts, 1)
                let fresh = try await session.inspect(runID: runID)
                try await self.performBoundaryAction(session: session, runID: runID,
                    snapshotID: fresh.snapshot.snapshotID, setsText: setsText)
                let freshCounts = await accessibility.counts()
                XCTAssertEqual(freshCounts.actions + freshCounts.texts, 2)
            }
        }
    }

    @MainActor
    func testSecurePerformActionIsRejectedBeforeApprovalOrNativeAction() async throws {
        let permissions = FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true))
        let windows = BoundaryComputerWindows(target: target())
        let accessibility = StatefulComputerAccessibility(secure: true)
        try await withBoundarySession(permissions: permissions, windows: windows,
                                       accessibility: accessibility) { session, runID in
            let first = try await session.inspect(runID: runID)
            let approvals = ComputerApprovalRecorder()
            let toolbox = ComputerToolbox(session: session, runID: runID, target: self.target(),
                requestApproval: { title, _ in approvals.titles.append(title); return true },
                onEvent: { _, _, _, _ in }, onPreview: { _ in })
            let outcome = try await toolbox.typedDispatch(name: "computer_perform_action", arguments: [
                "snapshot_id": .string(first.snapshot.snapshotID),
                "element_id": .string("e1"), "action": .string("press"),
            ])
            XCTAssertEqual(outcome.kind, .failed)
            XCTAssertEqual(outcome.error, .policyRejected("secure field"))
            XCTAssertTrue(approvals.titles.isEmpty)
            let counts = await accessibility.counts()
            XCTAssertEqual(counts.actions + counts.texts, 0)
        }
    }

    @MainActor
    func testDeclinedActionAndTextRequireFreshInspectionBeforeRetry() async throws {
        for setsText in [false, true] {
            let permissions = FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true))
            let windows = BoundaryComputerWindows(target: target())
            let accessibility = StatefulComputerAccessibility()
            try await withBoundarySession(permissions: permissions, windows: windows,
                                           accessibility: accessibility) { session, runID in
                let first = try await session.inspect(runID: runID)
                let approvals = ComputerApprovalRecorder()
                let toolbox = ComputerToolbox(session: session, runID: runID, target: self.target(),
                    requestApproval: { title, _ in approvals.titles.append(title); return false },
                    onEvent: { _, _, _, _ in }, onPreview: { _ in })
                var arguments: [String: JSONValue] = [
                    "snapshot_id": .string(first.snapshot.snapshotID), "element_id": .string("e1"),
                ]
                arguments[setsText ? "text" : "action"] = .string(setsText ? "draft" : "press")
                let outcome = try await toolbox.typedDispatch(
                    name: setsText ? "computer_set_text" : "computer_perform_action", arguments: arguments)
                XCTAssertEqual(outcome.kind, .declined)
                XCTAssertEqual(approvals.titles.count, 1)
                let counts = await accessibility.counts()
                XCTAssertEqual(counts.actions + counts.texts, 0)
                XCTAssertFalse(counts.hasSnapshot)
                await self.assertComputerError(.staleSnapshot) {
                    _ = try await session.describe(runID: runID, snapshotID: first.snapshot.snapshotID, elementID: "e1")
                }
                let fresh = try await session.inspect(runID: runID)
                _ = try await session.describe(runID: runID, snapshotID: fresh.snapshot.snapshotID, elementID: "e1")
            }
        }
    }

    @MainActor
    func testMLXDispatchNeverReplaysLiveComputerInspectionOrConsumedActionSuccess() async throws {
        for setsText in [false, true] {
            let permissions = FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true))
            let windows = BoundaryComputerWindows(target: target())
            let accessibility = StatefulComputerAccessibility()
            try await withBoundarySession(permissions: permissions, windows: windows,
                                           accessibility: accessibility) { session, runID in
                let approvals = ComputerApprovalRecorder()
                let toolbox = ComputerToolbox(session: session, runID: runID, target: self.target(),
                    requestApproval: { title, _ in approvals.titles.append(title); return true },
                    onEvent: { _, _, _, _ in }, onPreview: { _ in })
                let gate = MLXAgentToolDispatchGate(committedContentMutationEpoch: { 0 })
                let inspect = ToolCall(function: .init(name: "computer_inspect", arguments: [:]),
                                       id: UUID().uuidString)
                var observations: Set<String> = []
                for _ in 0..<3 {
                    observations.insert(try await gate.dispatch(inspect) { try await toolbox.dispatch($0) })
                }
                XCTAssertEqual(observations.count, 3, "Every inspect must return a fresh live snapshot")
                XCTAssertEqual(approvals.titles.count, 3)
                var arguments: [String: JSONValue] = [
                    "snapshot_id": .string("boundary-snapshot-3"), "element_id": .string("e1")
                ]
                arguments[setsText ? "text" : "action"] = .string(setsText ? "draft" : "press")
                let action = ToolCall(function: .init(
                    name: setsText ? "computer_set_text" : "computer_perform_action", arguments: arguments
                ), id: UUID().uuidString)
                let committed = try await gate.dispatch(action) { try await toolbox.dispatch($0) }
                XCTAssertTrue(committed.hasPrefix("OK:"))
                XCTAssertEqual(approvals.titles.count, 4)
                let stale = try await gate.dispatch(action) { try await toolbox.dispatch($0) }
                XCTAssertTrue(stale.hasPrefix("Error:"), "A consumed snapshot cannot replay cached action success")
                XCTAssertEqual(approvals.titles.count, 4, "Stale snapshot refusal precedes another approval")
                let counts = await accessibility.counts()
                XCTAssertEqual(counts.actions + counts.texts, 1)
                let fallback = await gate.verifiedResultsFallback()
                let finalization = await gate.finalizationPrompt(for: "Inspect the current fixture")
                XCTAssertNil(fallback, "Transient Computer observations are not cached finalization evidence")
                XCTAssertNil(finalization)
            }
        }
    }

    @MainActor
    func testEndedInspectionMustDrainBeforeNewLeaseAndCannotPublishOrInvalidateItsSnapshot() async throws {
        let ids = try await lifecycleRunIDs()
        let selected = target()
        let permissions = FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true))
        let windows = BoundaryComputerWindows(target: selected)
        let accessibility = StatefulComputerAccessibility()
        let session = ComputerUseSession(permissions: permissions, windows: windows, accessibility: accessibility)
        try await session.begin(runID: ids.old, target: selected)
        let oldSnapshot = try await session.inspect(runID: ids.old).snapshot.snapshotID
        let entered = ComputerAsyncLatch()
        let release = ComputerAsyncLatch()
        await windows.suspendNextCapture(entered: entered, release: release)
        let previews = ComputerPreviewRecorder()
        let toolbox = ComputerToolbox(session: session, runID: ids.old, target: selected,
            requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in },
            onPreview: { _ in previews.count += 1 })
        let inspection = Task { try await toolbox.typedDispatch(name: "computer_inspect", arguments: [:]) }
        await entered.wait()
        await session.end(runID: ids.old)
        await assertComputerError(.operationInProgress) {
            try await session.begin(runID: ids.new, target: selected)
        }
        await release.open()
        let outcome = try await inspection.value
        XCTAssertEqual(outcome.kind, .failed)
        XCTAssertEqual(previews.count, 0, "A result from the ended lease cannot reach the preview sink")

        do {
            try await session.begin(runID: ids.new, target: selected)
            await assertComputerError(.staleSnapshot) {
                try await session.perform(runID: ids.new, action: .press,
                    snapshotID: oldSnapshot, elementID: "e1")
            }
            let fresh = try await session.inspect(runID: ids.new)
            let clearsBeforeStaleCalls = await accessibility.counts().clears
            await session.end(runID: ids.old)
            await session.invalidateSnapshot(runID: ids.old)
            await assertComputerError(.noActiveRun) {
                try await session.perform(runID: ids.old, action: .press,
                    snapshotID: oldSnapshot, elementID: "e1")
            }
            let countsAfterStaleCalls = await accessibility.counts()
            XCTAssertEqual(countsAfterStaleCalls.clears, clearsBeforeStaleCalls)
            XCTAssertEqual(countsAfterStaleCalls.actions, 0)
            XCTAssertTrue(countsAfterStaleCalls.hasSnapshot)
            _ = try await session.describe(runID: ids.new,
                snapshotID: fresh.snapshot.snapshotID, elementID: "e1")
            try await session.perform(runID: ids.new, action: .press,
                snapshotID: fresh.snapshot.snapshotID, elementID: "e1")
            let finalCounts = await accessibility.counts()
            XCTAssertEqual(finalCounts.actions, 1)
        } catch {
            await session.shutdown()
            throw error
        }
        await session.shutdown()
    }

    @MainActor
    func testEndingRegistryClearHoldsAdmissionUntilJoinedAndStaleEndCannotClearNewLease() async throws {
        let ids = try await lifecycleRunIDs()
        let selected = target()
        let permissions = FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true))
        let windows = BoundaryComputerWindows(target: selected)
        let accessibility = StatefulComputerAccessibility()
        let session = ComputerUseSession(permissions: permissions, windows: windows, accessibility: accessibility)
        try await session.begin(runID: ids.old, target: selected)
        _ = try await session.inspect(runID: ids.old)
        let entered = ComputerAsyncLatch()
        let release = ComputerAsyncLatch()
        await accessibility.suspendNextClear(entered: entered, release: release)
        let ending = Task { await session.end(runID: ids.old) }
        await entered.wait()
        await assertComputerError(.operationInProgress) {
            try await session.begin(runID: ids.new, target: selected)
        }
        // A second end is stale, but must not release admission owned by the
        // first end's still-suspended registry clear.
        await session.end(runID: ids.old)
        await assertComputerError(.operationInProgress) {
            try await session.begin(runID: ids.new, target: selected)
        }
        await release.open()
        await ending.value

        do {
            try await session.begin(runID: ids.new, target: selected)
            let fresh = try await session.inspect(runID: ids.new)
            let before = await accessibility.counts().clears
            await session.end(runID: ids.old)
            let after = await accessibility.counts().clears
            XCTAssertEqual(after, before)
            _ = try await session.describe(runID: ids.new,
                snapshotID: fresh.snapshot.snapshotID, elementID: "e1")
        } catch {
            await session.shutdown()
            throw error
        }
        await session.shutdown()
    }

    @MainActor
    func testShutdownDuringBeginValidationOrClearCannotInstallDelayedLease() async throws {
        for suspendClear in [false, true] {
            let ids = try await lifecycleRunIDs()
            let selected = target()
            let permissions = FakeComputerPermissions(state: .init(screenCapture: true, accessibility: true))
            let windows = BoundaryComputerWindows(target: selected)
            let accessibility = StatefulComputerAccessibility()
            let session = ComputerUseSession(permissions: permissions, windows: windows, accessibility: accessibility)
            let entered = ComputerAsyncLatch()
            let release = ComputerAsyncLatch()
            if suspendClear {
                await accessibility.suspendNextClear(entered: entered, release: release)
            } else {
                await windows.suspendNextValidation(entered: entered, release: release)
            }
            let beginning = Task { try await session.begin(runID: ids.old, target: selected) }
            await entered.wait()
            await session.shutdown()
            await assertComputerError(.operationInProgress) {
                try await session.begin(runID: ids.new, target: selected)
            }
            await release.open()
            await assertComputerError(.noActiveRun) { try await beginning.value }
            await assertComputerError(.noActiveRun) { _ = try await session.inspect(runID: ids.old) }
            let cancelledCounts = await accessibility.counts()
            XCTAssertFalse(cancelledCounts.hasSnapshot)
            XCTAssertEqual(cancelledCounts.actions + cancelledCounts.texts, 0)

            do {
                try await session.begin(runID: ids.new, target: selected)
                let fresh = try await session.inspect(runID: ids.new)
                await session.end(runID: ids.old)
                _ = try await session.describe(runID: ids.new,
                    snapshotID: fresh.snapshot.snapshotID, elementID: "e1")
            } catch {
                await session.shutdown()
                throw error
            }
            await session.shutdown()
        }
    }

    @MainActor
    private func lifecycleRunIDs() async throws -> (old: RunSupervisor.RunID, new: RunSupervisor.RunID) {
        // Run IDs have an intentionally private initializer. A real supervisor
        // issues two distinct identities; these tests isolate the session's
        // admission rather than coupling it to a controller or native provider.
        let supervisor = RunSupervisor()
        let old = try supervisor.start(operation: { _ in })
        _ = try await supervisor.wait(for: old)
        let new = try supervisor.start(operation: { _ in })
        _ = try await supervisor.wait(for: new)
        XCTAssertNotEqual(old.id, new.id)
        return (old.id, new.id)
    }

    @MainActor
    private func withBoundarySession(permissions: FakeComputerPermissions,
                                     windows: BoundaryComputerWindows,
                                     accessibility: StatefulComputerAccessibility,
                                     body: (ComputerUseSession, RunSupervisor.RunID) async throws -> Void) async throws {
        let session = ComputerUseSession(permissions: permissions, windows: windows, accessibility: accessibility)
        let supervisor = RunSupervisor()
        let gate = ComputerTestGate()
        let handle = try supervisor.start(operation: { _ in await gate.wait() })
        do {
            try await session.begin(runID: handle.id, target: target())
            try await body(session, handle.id)
        } catch {
            await session.end(runID: handle.id)
            _ = supervisor.requestCancellation(for: handle.id)
            gate.open()
            _ = try? await supervisor.wait(for: handle)
            throw error
        }
        await session.end(runID: handle.id)
        _ = supervisor.requestCancellation(for: handle.id)
        gate.open()
        _ = try await supervisor.wait(for: handle)
    }

    @MainActor
    private func performBoundaryAction(session: ComputerUseSession, runID: RunSupervisor.RunID,
                                       snapshotID: String, setsText: Bool) async throws {
        if setsText {
            try await session.setText(runID: runID, text: "draft", snapshotID: snapshotID, elementID: "e1")
        } else {
            try await session.perform(runID: runID, action: .press, snapshotID: snapshotID, elementID: "e1")
        }
    }

    @MainActor
    private func assertComputerError(_ expected: ComputerUseError,
                                     operation: () async throws -> Void,
                                     file: StaticString = #filePath, line: UInt = #line) async {
        do {
            try await operation()
            XCTFail("Expected Computer Use refusal: \(expected)", file: file, line: line)
        } catch {
            XCTAssertEqual(error as? ComputerUseError, expected, file: file, line: line)
        }
    }

    @MainActor
    private func makeCompletedRunID(
        supervisor: RunSupervisor,
        active: RunSupervisor.RunHandle,
        gate: ComputerTestGate
    ) async throws -> RunSupervisor.RunID {
        _ = supervisor.requestCancellation(for: active.id)
        gate.open()
        _ = try await supervisor.wait(for: active)
        let second = try supervisor.start(operation: { _ in })
        _ = try await supervisor.wait(for: second)
        return second.id
    }
}

@MainActor
private final class ComputerTestGate {
    private var isOpen = false
    private var continuation: CheckedContinuation<Void, Never>?
    func wait() async {
        guard !isOpen else { return }
        await withCheckedContinuation { continuation in
            self.continuation = continuation
        }
    }
    func open() {
        guard !isOpen else { return }
        isOpen = true
        continuation?.resume()
        continuation = nil
    }
}

@MainActor
private final class ComputerApprovalRecorder {
    var titles: [String] = []
}

@MainActor
private final class ComputerPreviewRecorder {
    var count = 0
}

private actor ComputerAsyncLatch {
    private var openState = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    func wait() async {
        guard !openState else { return }
        await withCheckedContinuation { continuation in
            waiters.append(continuation)
        }
    }

    func open() {
        guard !openState else { return }
        openState = true
        let pending = waiters
        waiters.removeAll()
        for continuation in pending {
            continuation.resume()
        }
    }

    func isOpen() -> Bool { openState }
}
