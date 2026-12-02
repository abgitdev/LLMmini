import AppKit
import SwiftUI

// MARK: - The state of a run

/// What a run is doing, in the six words VoiceOver says for its mark.
///
/// The icon's blue appears only where the model is working right now: a filled
/// pupil while it reads, thinks or writes, and a ring pupil while the run waits
/// for a tool or for the user. Every other state is grey, and red is kept for
/// a run or step that stopped with an error.
enum RunMark: String, CaseIterable, Equatable, Sendable {
    case working, waitingForTool, waitingForUser, waiting, paused, done, stopped, failed

    enum Tone: Equatable, Sendable { case live, neutral, error }

    var tone: Tone {
        switch self {
        case .working, .waitingForTool, .waitingForUser: .live
        case .failed: .error
        case .waiting, .paused, .done, .stopped: .neutral
        }
    }

    /// The model works, or the run waits for a tool or for the user.
    var isActive: Bool { tone == .live }

    var accessibilityLabel: String {
        switch self {
        case .working: String(localized: "Working")
        case .waitingForTool: String(localized: "Waiting for a tool")
        case .waitingForUser: String(localized: "Waiting for you")
        case .waiting: String(localized: "Waiting")
        case .paused: String(localized: "Paused")
        case .done: String(localized: "Done")
        case .stopped, .failed: String(localized: "Stopped")
        }
    }
}

/// The nine things the eye does. It is the app icon's sign, a rounded square
/// with a pupil, and the lightbulb that used to light up while the model
/// reasons is folded into it as the ring that grows out of the pupil.
enum EyeBehaviour: String, CaseIterable, Equatable, Sendable {
    /// Eye closed: nothing is going on and the model is not loaded.
    case asleep
    /// Grey pupil that blinks now and then: nothing is going on.
    case waiting
    /// The pupil scans two lines, left to right.
    case reading
    /// The pupil looks up and drifts; a ring grows out of it and fades.
    case thinking
    /// One steady sweep along the lower line.
    case writing
    /// A ring pupil looks aside while a small dot goes round.
    case waitingForTool
    /// A ring pupil looks straight at the user and breathes.
    case waitingForYou
    /// A content squint, without colour.
    case done
    /// One short shake; a small red pupil.
    case error

    enum Pupil: Equatable, Sendable { case none, filled, ring }

    var pupil: Pupil {
        switch self {
        case .asleep, .done: .none
        case .waiting, .reading, .thinking, .writing, .error: .filled
        case .waitingForTool, .waitingForYou: .ring
        }
    }

    var tone: RunMark.Tone {
        switch self {
        case .reading, .thinking, .writing, .waitingForTool, .waitingForYou: .live
        case .asleep, .waiting, .done: .neutral
        case .error: .error
        }
    }

    /// The motion that goes on for as long as the state lasts.
    var hasContinuousMotion: Bool {
        switch self {
        case .reading, .thinking, .writing, .waitingForTool, .waitingForYou: true
        case .asleep, .waiting, .done, .error: false
        }
    }

    /// The eye is open and has a pupil that can blink.
    var canBlink: Bool { pupil != .none && self != .error }
}

/// The owner's choice in Settings ▸ General ▸ Appearance.
enum EyeAnimation: String, CaseIterable, Identifiable, Sendable {
    /// Every behaviour moves as designed.
    case lively
    /// Colour and an occasional blink only.
    case calm
    /// A still mark.
    case off

    static let preferenceKey = "eyeAnimation"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .lively: String(localized: "Lively")
        case .calm: String(localized: "Calm")
        case .off: String(localized: "Off")
        }
    }

    static func stored(_ rawValue: String?) -> EyeAnimation {
        rawValue.flatMap(EyeAnimation.init(rawValue:)) ?? .lively
    }

    /// The system's Reduce Motion allows Calm at most.
    func effective(reduceMotion: Bool) -> EyeAnimation {
        reduceMotion && self == .lively ? .calm : self
    }
}

/// Machine state decides the mark and the eye. Free-form status text never does.
enum RunMarkPolicy {
    /// Tools whose work is the model itself reading, thinking or writing.
    static let modelBackedTools: Set<String> = [SubagentToolProvider.toolName, CouncilToolProvider.toolName]

    /// What the eye does for a live run. Only real reasoning looks up and
    /// lights; a run that is pausing, stopping or waiting for a hand-off is
    /// winding down and rests, grey.
    static func behaviour(for state: RunActivityState) -> EyeBehaviour {
        if state.isWaitingForUser { return .waitingForYou }
        if state.isWaitingForMemory { return .waiting }
        switch state {
        case .runningTerminal:
            return .waitingForTool
        case .runningTool(let name, _, _):
            // A subagent and the Council are the model at work behind a tool call.
            return modelBackedTools.contains(name) ? .thinking : .waitingForTool
        case .readingContext, .preparingNextStep, .preparingFiles:
            return .reading
        case .reasoning, .preparingCouncil, .council:
            return .thinking
        case .composing, .preparingToolCall, .editingFiles, .preparingTool:
            return .writing
        case .text:
            // Work without a finer state (preparing a response, compacting,
            // finishing): the model is busy, which is not reasoning.
            return .reading
        case .pausing, .stopping, .waitingForHandoff, .waitingForMemory, .waitingForApproval, .waitingForAnswer:
            return .waiting
        }
    }

    static func mark(for state: RunActivityState) -> RunMark {
        mark(for: behaviour(for: state))
    }

    /// The run's state in words, for the eye's VoiceOver name.
    static func mark(for behaviour: EyeBehaviour) -> RunMark {
        switch behaviour {
        case .reading, .thinking, .writing: .working
        case .waitingForTool: .waitingForTool
        case .waitingForYou: .waitingForUser
        case .waiting: .waiting
        case .asleep: .paused
        case .done: .done
        case .error: .failed
        }
    }

    /// A saved run that is not going on. `isCritical` is the recovery
    /// presentation's own verdict for a run that needs attention.
    static func mark(forSaved status: AgentRunStatus, isCritical: Bool) -> RunMark? {
        switch status {
        case .completed: .done
        case .cancelled: .stopped
        case .failed, .incomplete: .failed
        // A pause the recovery marks as needing attention (context limit,
        // not enough memory, a failed operation, an outcome to review) waits
        // for the user's Resume or Compact & Continue: it is not an error.
        case .pausedByUser, .pausedResumable, .pausedForContext, .interruptedByShutdown:
            isCritical ? .waitingForUser : .paused
        case .queued, .running, .compacting, .recovering, .retryBackoff, .waitingForApproval: nil
        }
    }

    /// What the eye does for a run that is not going on. A paused or stopped
    /// run rests: the eye is open while its model is still in memory, and
    /// closed once the model is not loaded.
    static func behaviour(forSaved mark: RunMark, isModelLoaded: Bool) -> EyeBehaviour {
        switch mark {
        case .done: .done
        case .failed: .error
        case .paused, .stopped, .waiting: isModelLoaded ? .waiting : .asleep
        case .working: .thinking
        case .waitingForTool: .waitingForTool
        case .waitingForUser: .waitingForYou
        }
    }

    /// The run line states an action; the eye already says it is going on.
    static func actionText(_ text: String) -> String {
        var value = text.trimmingCharacters(in: .whitespacesAndNewlines)
        while value.hasSuffix("…") || value.hasSuffix("...") {
            value = String(value.dropLast(value.hasSuffix("…") ? 1 : 3))
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return value.isEmpty ? text : value
    }
}

/// Colours of the marks and of the quiet text around them. Increase Contrast
/// strengthens the blue, the grey marks, the muted text and the hairline.
enum RunMarkPalette {
    static func nativeColor(_ tone: RunMark.Tone, increasedContrast: Bool) -> NSColor {
        switch tone {
        case .live: increasedContrast ? LLMiniUI.Native.liveStrong : LLMiniUI.Native.live
        case .neutral: increasedContrast ? LLMiniUI.Native.inkMuted : LLMiniUI.Native.inkQuiet
        case .error: LLMiniUI.Native.danger
        }
    }

    static func color(_ tone: RunMark.Tone, increasedContrast: Bool) -> Color {
        Color(nsColor: nativeColor(tone, increasedContrast: increasedContrast))
    }

    static func mutedText(increasedContrast: Bool) -> Color {
        increasedContrast ? LLMiniUI.textSecondary : LLMiniUI.textMuted
    }

    static func hairline(increasedContrast: Bool) -> Color {
        increasedContrast ? LLMiniUI.outline : LLMiniUI.line
    }
}

// MARK: - The eye

/// What every mark's layers share: no implicit animation when a value
/// changes, and a frame rate cap for the motions that last.
@MainActor
enum RunMarkLayers {
    /// Model values change with the state, never with an implicit animation.
    static let noImplicitActions: [String: any CAAction] = [
        "position": NSNull(), "bounds": NSNull(), "path": NSNull(), "opacity": NSNull(), "hidden": NSNull(),
        "transform": NSNull(), "fillColor": NSNull(), "strokeColor": NSNull(), "lineWidth": NSNull(),
        "frame": NSNull(), "contents": NSNull(),
    ]

    /// The marks are small and slow: 30 frames a second is enough, and the
    /// render server does not redraw at the display's full rate while MLX
    /// is using the GPU.
    static let frameRate = CAFrameRateRange(minimum: 10, maximum: 30, preferred: 30)

    static func add(_ animation: CAAnimation, to layer: CALayer, forKey key: String) {
        animation.preferredFrameRateRange = frameRate
        layer.add(animation, forKey: key)
    }

    #if DEBUG
    /// The highest frame rate any of the layers' motions asks for.
    static func maximumFrameRate(_ layers: [CALayer]) -> Float {
        layers.flatMap { layer in (layer.animationKeys() ?? []).compactMap { layer.animation(forKey: $0) } }
            .map(\.preferredFrameRateRange.maximum).max() ?? 0
    }
    #endif
}

/// The eye's colours, resolved per appearance by the view that draws them.
struct EyeColors: Equatable {
    /// The rounded square.
    var frame: NSColor
    /// The rounded square of a closed eye, the closed lid and the squint.
    var quiet: NSColor
    /// A pupil that is not working, and the dot that goes round.
    var idle: NSColor
    var live: NSColor
    var error: NSColor

    static func standard(increasedContrast: Bool) -> EyeColors {
        EyeColors(frame: increasedContrast ? LLMiniUI.Native.ink : LLMiniUI.Native.inkMuted,
                  quiet: increasedContrast ? LLMiniUI.Native.inkMuted : LLMiniUI.Native.inkQuiet,
                  idle: increasedContrast ? LLMiniUI.Native.ink : LLMiniUI.Native.inkMuted,
                  live: increasedContrast ? LLMiniUI.Native.liveStrong : LLMiniUI.Native.live,
                  error: LLMiniUI.Native.danger)
    }
}

/// Where everything in the eye is, for a view of a given side. The numbers
/// are the approved sketch's (a 44-unit eye), scaled.
struct EyeGeometry: Equatable {
    /// The eye's size in the run line: what the eye had in the status box.
    static let runLineSide: CGFloat = 18
    let side: CGFloat
    /// One unit of the sketch. The view is 50 units: the 44-unit eye and, on
    /// each side, the 3 units its shake needs.
    private var unit: CGFloat { side / 50 }
    var frameSide: CGFloat { side * 44 / 50 }
    var lineWidth: CGFloat { max(1.2, 2 * unit) }
    var cornerRadius: CGFloat { 13 * unit }
    var pupilDiameter: CGFloat { max(4, 12 * unit) }
    var smallPupilDiameter: CGFloat { max(3, 8 * unit) }
    var ringPupilDiameter: CGFloat { pupilDiameter }
    var wideRingPupilDiameter: CGFloat { max(4.6, 14 * unit) }
    var ringLineWidth: CGFloat { max(1.2, 2 * unit) }
    var haloLineWidth: CGFloat { max(1, 1.5 * unit) }
    var orbitDotDiameter: CGFloat { max(1.6, 4 * unit) }
    /// The dot goes round just inside the frame, clear of the pupil.
    var orbitRadius: CGFloat { 21.2 * unit }
    var lidLength: CGFloat { max(6, 16 * unit) }

    /// An offset from the centre in the sketch's units; `down` is positive
    /// towards the lower edge, as in the sketch.
    func offset(_ x: CGFloat, down y: CGFloat) -> CGSize { CGSize(width: x * unit, height: y * unit) }

    /// Where the pupil rests in each state: the pose a still mark shows.
    func restingOffset(_ behaviour: EyeBehaviour) -> CGSize {
        switch behaviour {
        case .reading: offset(-5, down: -5)
        case .thinking: offset(0, down: -8.5)
        case .writing: offset(4, down: 5)
        case .waitingForTool: offset(9, down: 0)
        case .asleep, .waiting, .waitingForYou, .done, .error: .zero
        }
    }

    /// The reading eye scans two lines: left to right, then the next line.
    var readingPath: [CGSize] {
        [offset(-9, down: -5), offset(9, down: -5), offset(-9, down: 4), offset(9, down: 4), offset(-9, down: -5)]
    }
    static let readingKeyTimes: [NSNumber] = [0, 0.45, 0.5, 0.95, 1]
    static let readingSeconds: CFTimeInterval = 2.4

    /// The thinking eye looks up and drifts.
    var thinkingPath: [CGSize] { [offset(-4, down: -8), offset(4, down: -9), offset(-4, down: -8)] }
    static let thinkingSeconds: CFTimeInterval = 3
    /// The ring that grows out of the pupil and fades: the former lightbulb.
    var haloCentre: CGSize { offset(0, down: -8) }
    static let haloSeconds: CFTimeInterval = 1.6
    static let haloScale: CGFloat = 2.4

    /// The writing eye makes one steady sweep along the lower line.
    var writingPath: [CGSize] { [offset(-9, down: 5), offset(9, down: 5), offset(-9, down: 5)] }
    static let writingKeyTimes: [NSNumber] = [0, 0.9, 1]
    static let writingSeconds: CFTimeInterval = 1.8

    static let orbitSeconds: CFTimeInterval = 1.4
    static let breathSeconds: CFTimeInterval = 1.6
    static let breathScale: CGFloat = 1.25
    static let blinkSeconds: CFTimeInterval = 0.4
    /// "Now and then": a blink every few seconds, never on a fixed beat with
    /// anything else on screen.
    static let blinkInterval: TimeInterval = 4
    /// One short shake: left, right, and settle.
    var shakeOffsets: [CGFloat] { [0, -3, 3, -2, 2, 0].map { $0 * unit } }
    static let shakeSeconds: CFTimeInterval = 0.72
}

/// The eye, drawn by Core Animation. Every motion that lasts runs on the
/// render server, so no SwiftUI state, layout, timeline or app timer changes
/// while it plays, and it stops when its window is not visible. The only
/// timer is the one that makes an idle eye blink every few seconds; it runs
/// while the window is visible and the app is in front, and never otherwise.
@MainActor
final class EyeMarkView: WindowActivityNSView {
    private let body = CALayer()
    private let frameLayer = CAShapeLayer()
    private let halo = CAShapeLayer()
    private let pupil = CAShapeLayer()
    private let orbit = CALayer()
    private let orbitDot = CAShapeLayer()
    private let stroke = CAShapeLayer()

    private(set) var behaviour = EyeBehaviour.waiting
    private(set) var motion = EyeAnimation.lively
    private var colors = EyeColors.standard(increasedContrast: false)
    private var geometry: EyeGeometry
    private var blinkTimer: Timer?
    /// The bounds the layers were last drawn for. A layout pass that does not
    /// change them leaves the layers, and a motion that is playing, alone.
    private var drawnBounds: CGRect?
    /// Read from the app when the view joins a window.
    private var isApplicationActive = true
    /// The error's shake plays once, when the state appears.
    private var hasShaken = false
    /// False while a scroll view has moved the eye out of sight.
    private(set) var isOnScreen = true

    init(side: CGFloat = EyeGeometry.runLineSide) {
        geometry = EyeGeometry(side: side)
        super.init(frame: NSRect(x: 0, y: 0, width: side, height: side))
        wantsLayer = true
        layer?.masksToBounds = false
        layer?.addSublayer(body)
        for sublayer in [frameLayer, halo, pupil, orbit, stroke] { body.addSublayer(sublayer) }
        orbit.addSublayer(orbitDot)
        for sublayer in [frameLayer, halo, pupil, orbitDot, stroke, body, orbit] {
            sublayer.actions = RunMarkLayers.noImplicitActions
        }
        identifier = Self.viewIdentifier
        setAccessibilityElement(false)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    static let viewIdentifier = NSUserInterfaceItemIdentifier("llmini.mark.eye")

    override var intrinsicContentSize: NSSize { NSSize(width: geometry.side, height: geometry.side) }
    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    #if DEBUG
    /// The names of the motions that are playing now.
    var animationsForTesting: Set<String> {
        let layers: [(CALayer, String)] = [(pupil, "pupil."), (halo, "halo."), (orbit, "orbit."), (body, "body.")]
        var names = Set<String>()
        for (layer, prefix) in layers {
            for key in layer.animationKeys() ?? [] { names.insert(prefix + key) }
        }
        return names
    }
    var hasBlinkTimerForTesting: Bool { blinkTimer?.isValid == true }
    var pupilOffsetForTesting: CGSize {
        CGSize(width: pupil.position.x - body.bounds.midX, height: body.bounds.midY - pupil.position.y)
    }
    var showsPupilForTesting: Bool { !pupil.isHidden }
    var showsStrokeForTesting: Bool { !stroke.isHidden }
    var showsOrbitForTesting: Bool { !orbit.isHidden }
    var showsHaloForTesting: Bool { !halo.isHidden }
    var pupilIsRingForTesting: Bool { pupil.fillColor == nil && pupil.strokeColor != nil }
    func blinkForTesting() { blink() }
    func setApplicationActiveForTesting(_ active: Bool) { isApplicationActive = active; reconcileBlinking() }
    var maximumFrameRateForTesting: Float { RunMarkLayers.maximumFrameRate([pupil, halo, orbit, body]) }
    var hasImplicitActionsForTesting: Bool {
        [frameLayer, halo, pupil, orbit, orbitDot, stroke, body].contains { layer in
            ["path", "position", "fillColor", "strokeColor", "opacity"].contains { layer.action(forKey: $0) != nil }
        }
    }
    #endif

    func update(behaviour: EyeBehaviour, motion: EyeAnimation, colors: EyeColors, side: CGFloat, isOnScreen: Bool = true) {
        let sideChanged = geometry.side != side
        if self.isOnScreen != isOnScreen {
            self.isOnScreen = isOnScreen
            if self.behaviour == behaviour && self.motion == motion && self.colors == colors && !sideChanged {
                reconcileMotion()
                return
            }
        }
        guard self.behaviour != behaviour || self.motion != motion || self.colors != colors || sideChanged else { return }
        if self.behaviour != behaviour { hasShaken = false }
        self.behaviour = behaviour
        self.motion = motion
        self.colors = colors
        if sideChanged {
            geometry = EyeGeometry(side: side)
            invalidateIntrinsicContentSize()
        }
        redraw()
    }

    override func layout() {
        super.layout()
        if drawnBounds != bounds { redraw() }
    }

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        redraw()
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        let center = NotificationCenter.default
        center.removeObserver(self, name: NSApplication.didBecomeActiveNotification, object: nil)
        center.removeObserver(self, name: NSApplication.didResignActiveNotification, object: nil)
        if window != nil {
            center.addObserver(self, selector: #selector(applicationActivityChanged(_:)),
                name: NSApplication.didBecomeActiveNotification, object: nil)
            center.addObserver(self, selector: #selector(applicationActivityChanged(_:)),
                name: NSApplication.didResignActiveNotification, object: nil)
            isApplicationActive = NSApp.isActive
        }
        reconcileMotion()
    }

    @objc private func applicationActivityChanged(_ notification: Notification) {
        isApplicationActive = notification.name == NSApplication.didBecomeActiveNotification
        // Only the blink's timer depends on the app being in front. A motion
        // on the render server goes on for as long as the window can be seen.
        reconcileBlinking()
    }

    override func windowActivityDidChange() { reconcileMotion() }

    /// The representable is going away: nothing may keep running.
    func stop() {
        stopBlinking()
        removeMotion()
    }

    // MARK: Drawing

    private func resolved(_ color: NSColor) -> CGColor {
        var value = color.cgColor
        effectiveAppearance.performAsCurrentDrawingAppearance { value = color.cgColor }
        return value
    }

    private func circle(diameter: CGFloat) -> CGPath {
        CGPath(ellipseIn: CGRect(x: 0, y: 0, width: diameter, height: diameter), transform: nil)
    }

    /// A layer at `offset` from the centre; the sketch's "down" is towards
    /// the lower edge of this unflipped layer.
    private func point(_ offset: CGSize) -> CGPoint {
        CGPoint(x: body.bounds.midX + offset.width, y: body.bounds.midY - offset.height)
    }

    private func redraw() {
        removeMotion()
        drawnBounds = bounds
        body.frame = bounds
        let centre = CGPoint(x: body.bounds.midX, y: body.bounds.midY)

        // The rounded square.
        let frameRect = CGRect(x: centre.x - geometry.frameSide / 2, y: centre.y - geometry.frameSide / 2,
                               width: geometry.frameSide, height: geometry.frameSide)
            .insetBy(dx: geometry.lineWidth / 2, dy: geometry.lineWidth / 2)
        frameLayer.frame = body.bounds
        frameLayer.path = CGPath(roundedRect: frameRect,
            cornerWidth: max(0, geometry.cornerRadius - geometry.lineWidth / 2),
            cornerHeight: max(0, geometry.cornerRadius - geometry.lineWidth / 2), transform: nil)
        frameLayer.fillColor = nil
        frameLayer.lineWidth = geometry.lineWidth
        frameLayer.strokeColor = resolved(behaviour == .error ? colors.error
            : behaviour == .asleep ? colors.quiet : colors.frame)

        // The pupil: filled, a ring, or none.
        let diameter: CGFloat
        switch behaviour {
        case .error: diameter = geometry.smallPupilDiameter
        case .waitingForYou: diameter = geometry.wideRingPupilDiameter
        default: diameter = geometry.pupilDiameter
        }
        pupil.isHidden = behaviour.pupil == .none
        pupil.bounds = CGRect(x: 0, y: 0, width: diameter, height: diameter)
        pupil.position = point(geometry.restingOffset(behaviour))
        pupil.transform = CATransform3DIdentity
        let pupilColor = resolved(behaviour.tone == .live ? colors.live
            : behaviour.tone == .error ? colors.error : colors.idle)
        if behaviour.pupil == .ring {
            let inset = geometry.ringLineWidth / 2
            pupil.path = CGPath(ellipseIn: pupil.bounds.insetBy(dx: inset, dy: inset), transform: nil)
            pupil.fillColor = nil
            pupil.strokeColor = pupilColor
            pupil.lineWidth = geometry.ringLineWidth
        } else {
            pupil.path = circle(diameter: diameter)
            pupil.fillColor = pupilColor
            pupil.strokeColor = nil
            pupil.lineWidth = 0
        }

        // The ring that grows out of a thinking pupil. Still, it is a faint
        // ring around the pupil: the bulb is simply on.
        halo.isHidden = behaviour != .thinking
        halo.bounds = CGRect(x: 0, y: 0, width: geometry.pupilDiameter, height: geometry.pupilDiameter)
        halo.position = point(geometry.haloCentre)
        let haloInset = geometry.haloLineWidth / 2
        halo.path = CGPath(ellipseIn: halo.bounds.insetBy(dx: haloInset, dy: haloInset), transform: nil)
        halo.fillColor = nil
        halo.strokeColor = resolved(colors.live)
        halo.lineWidth = geometry.haloLineWidth
        halo.transform = CATransform3DMakeScale(1.7, 1.7, 1)
        halo.opacity = 0.45

        // The dot that goes round while a tool runs.
        orbit.isHidden = behaviour != .waitingForTool
        orbit.bounds = body.bounds
        orbit.position = centre
        orbit.transform = CATransform3DIdentity
        let dot = geometry.orbitDotDiameter
        orbitDot.bounds = CGRect(x: 0, y: 0, width: dot, height: dot)
        orbitDot.path = circle(diameter: dot)
        orbitDot.fillColor = resolved(colors.idle)
        // At rest the dot sits at the upper left, as in the sketch.
        let diagonal = geometry.orbitRadius / 2.squareRoot()
        orbitDot.position = CGPoint(x: orbit.bounds.midX - diagonal, y: orbit.bounds.midY + diagonal)

        // A closed lid, or the content squint of a finished run.
        stroke.frame = body.bounds
        stroke.fillColor = nil
        stroke.lineCap = .round
        stroke.lineWidth = geometry.lineWidth
        stroke.strokeColor = resolved(behaviour == .done ? colors.idle : colors.quiet)
        switch behaviour {
        case .asleep:
            let path = CGMutablePath()
            path.move(to: CGPoint(x: centre.x - geometry.lidLength / 2, y: centre.y))
            path.addLine(to: CGPoint(x: centre.x + geometry.lidLength / 2, y: centre.y))
            stroke.path = path
            stroke.isHidden = false
        case .done:
            // The sketch's arc, M3 3 c2.5 5 13.5 5 16 0 in a 22 × 12 box.
            let path = CGMutablePath()
            path.move(to: point(geometry.offset(-8, down: -3)))
            path.addCurve(to: point(geometry.offset(8, down: -3)),
                          control1: point(geometry.offset(-5.5, down: 2)),
                          control2: point(geometry.offset(5.5, down: 2)))
            stroke.path = path
            stroke.isHidden = false
        default:
            stroke.path = nil
            stroke.isHidden = true
        }
        reconcileMotion()
    }

    // MARK: Motion

    private var playsMotion: Bool { motion == .lively && windowActivityVisible && isOnScreen }

    private func removeMotion() {
        let layers: [CALayer] = [pupil, halo, orbit, body]
        for layer in layers { layer.removeAllAnimations() }
    }

    private func reconcileMotion() {
        removeMotion()
        if playsMotion { addMotion() }
        reconcileBlinking()
    }

    private func positions(_ offsets: [CGSize]) -> [NSValue] { offsets.map { NSValue(point: point($0)) } }

    private func addMotion() {
        switch behaviour {
        case .reading:
            let scan = CAKeyframeAnimation(keyPath: "position")
            scan.values = positions(geometry.readingPath)
            scan.keyTimes = EyeGeometry.readingKeyTimes
            scan.duration = EyeGeometry.readingSeconds
            scan.calculationMode = .linear
            scan.repeatCount = .infinity
            RunMarkLayers.add(scan, to: pupil, forKey: "read")
        case .thinking:
            let drift = CAKeyframeAnimation(keyPath: "position")
            drift.values = positions(geometry.thinkingPath)
            drift.keyTimes = [0, 0.5, 1]
            drift.timingFunctions = [CAMediaTimingFunction(name: .easeInEaseOut), CAMediaTimingFunction(name: .easeInEaseOut)]
            drift.duration = EyeGeometry.thinkingSeconds
            drift.repeatCount = .infinity
            RunMarkLayers.add(drift, to: pupil, forKey: "think")
            let grow = CABasicAnimation(keyPath: "transform.scale")
            grow.fromValue = 1
            grow.toValue = EyeGeometry.haloScale
            let fade = CABasicAnimation(keyPath: "opacity")
            fade.fromValue = 0.9
            fade.toValue = 0
            let light = CAAnimationGroup()
            light.animations = [grow, fade]
            light.duration = EyeGeometry.haloSeconds
            light.timingFunction = CAMediaTimingFunction(name: .easeOut)
            light.repeatCount = .infinity
            RunMarkLayers.add(light, to: halo, forKey: "light")
        case .writing:
            let sweep = CAKeyframeAnimation(keyPath: "position")
            sweep.values = positions(geometry.writingPath)
            sweep.keyTimes = EyeGeometry.writingKeyTimes
            sweep.duration = EyeGeometry.writingSeconds
            sweep.calculationMode = .linear
            sweep.repeatCount = .infinity
            RunMarkLayers.add(sweep, to: pupil, forKey: "write")
        case .waitingForTool:
            let turn = CABasicAnimation(keyPath: "transform.rotation.z")
            turn.fromValue = 0
            // Clockwise on screen, as in the sketch.
            turn.toValue = -2 * Double.pi
            turn.duration = EyeGeometry.orbitSeconds
            turn.repeatCount = .infinity
            RunMarkLayers.add(turn, to: orbit, forKey: "turn")
        case .waitingForYou:
            let breath = CABasicAnimation(keyPath: "transform.scale")
            breath.fromValue = 1
            breath.toValue = EyeGeometry.breathScale
            breath.duration = EyeGeometry.breathSeconds / 2
            breath.autoreverses = true
            breath.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
            breath.repeatCount = .infinity
            RunMarkLayers.add(breath, to: pupil, forKey: "breathe")
        case .error:
            guard !hasShaken else { return }
            hasShaken = true
            let shake = CAKeyframeAnimation(keyPath: "position.x")
            shake.values = geometry.shakeOffsets.map { body.position.x + $0 }
            shake.duration = EyeGeometry.shakeSeconds
            shake.calculationMode = .linear
            RunMarkLayers.add(shake, to: body, forKey: "shake")
        case .asleep, .waiting, .done:
            break
        }
    }

    // MARK: Blinking

    /// Lively: an idle eye blinks now and then. Calm: every open eye does,
    /// and nothing else moves. Off: nothing moves.
    private var blinks: Bool {
        guard windowActivityVisible, isOnScreen, isApplicationActive, behaviour.canBlink else { return false }
        switch motion {
        case .lively: return behaviour == .waiting
        case .calm: return true
        case .off: return false
        }
    }

    private func reconcileBlinking() {
        guard blinks else { stopBlinking(); return }
        guard blinkTimer == nil else { return }
        let timer = Timer(timeInterval: EyeGeometry.blinkInterval, target: self,
                          selector: #selector(blinkTimerFired), userInfo: nil, repeats: true)
        // The exact moment does not matter: let the system batch the wake-up.
        timer.tolerance = EyeGeometry.blinkInterval / 4
        RunLoop.main.add(timer, forMode: .common)
        blinkTimer = timer
    }

    private func stopBlinking() {
        blinkTimer?.invalidate()
        blinkTimer = nil
    }

    @objc private func blinkTimerFired() {
        guard blinks else { stopBlinking(); return }
        blink()
    }

    /// The pupil flattens for a moment.
    private func blink() {
        let close = CAKeyframeAnimation(keyPath: "transform.scale.y")
        close.values = [1, 0.1, 1]
        close.keyTimes = [0, 0.5, 1]
        close.duration = EyeGeometry.blinkSeconds
        close.calculationMode = .linear
        RunMarkLayers.add(close, to: pupil, forKey: "blink")
    }
}

/// The eye as a SwiftUI leaf. It follows the Eye animation setting and the
/// system's Reduce Motion and Increase Contrast.
struct EyeMarkGlyph: NSViewRepresentable {
    let behaviour: EyeBehaviour
    var side: CGFloat = EyeGeometry.runLineSide
    /// A fixed choice for a specimen; the setting otherwise.
    var animation: EyeAnimation? = nil
    /// False while a scroll view has moved the eye out of sight: it rests.
    var isOnScreen = true
    @AppStorage(EyeAnimation.preferenceKey) private var storedAnimation = EyeAnimation.lively.rawValue
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.colorSchemeContrast) private var contrast

    func makeNSView(context: Context) -> EyeMarkView { EyeMarkView(side: side) }

    func updateNSView(_ view: EyeMarkView, context: Context) {
        let chosen = animation ?? EyeAnimation.stored(storedAnimation)
        view.update(behaviour: behaviour, motion: chosen.effective(reduceMotion: reduceMotion),
            colors: .standard(increasedContrast: contrast == .increased), side: side, isOnScreen: isOnScreen)
    }

    func sizeThatFits(_ proposal: ProposedViewSize, nsView: EyeMarkView, context: Context) -> CGSize? {
        CGSize(width: side, height: side)
    }

    static func dismantleNSView(_ view: EyeMarkView, coordinator: ()) { view.stop() }
}

/// The eye as it is mounted in the app: it rests while a scroll view (the
/// transcript, a short pane) has moved it out of sight, and moves again when
/// it comes back. Outside a scroll view it is always on screen.
struct EyeMark: View {
    let behaviour: EyeBehaviour
    var side: CGFloat = EyeGeometry.runLineSide
    @State private var isOnScreen = true

    var body: some View {
        EyeMarkGlyph(behaviour: behaviour, side: side, isOnScreen: isOnScreen)
            .frame(width: side, height: side)
            .onScrollVisibilityChange(threshold: 0.01) { isOnScreen = $0 }
    }
}

/// The eye of a run, with the run's state as its VoiceOver name.
struct RunEyeView: View {
    let behaviour: EyeBehaviour
    /// The state in words; by default what the behaviour itself says.
    var mark: RunMark? = nil
    var side: CGFloat = EyeGeometry.runLineSide

    private var resolvedMark: RunMark { mark ?? RunMarkPolicy.mark(for: behaviour) }

    var body: some View {
        EyeMark(behaviour: behaviour, side: side)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(resolvedMark.accessibilityLabel)
            .accessibilityAddTraits(.isImage)
            .accessibilityIdentifier("run.mark." + resolvedMark.rawValue)
            .help(resolvedMark.accessibilityLabel)
    }
}

// MARK: - The small marks

/// A dot or a ring drawn by Core Animation, beside a plan step, a model's
/// name and a conversation in the sidebar. The soft pulse of a working dot
/// runs on the render server, and only when the eye's animation is Lively.
@MainActor
final class RunMarkGlyphView: WindowActivityNSView {
    enum Glyph: Equatable { case dot, ring, hollow }
    /// What the mark stands beside: a plan step, the model's state, or a
    /// conversation in the sidebar.
    enum Role: String { case plan, model, sidebar }

    static let side: CGFloat = 14
    private let shape = CAShapeLayer()
    private var glyph = Glyph.dot
    private var color = LLMiniUI.Native.live
    private var diameter: CGFloat = 7
    private var pulses = false
    var role = Role.plan {
        didSet { identifier = Self.identifier(for: role) }
    }

    static func identifier(for role: Role) -> NSUserInterfaceItemIdentifier {
        NSUserInterfaceItemIdentifier("llmini.mark." + role.rawValue)
    }

    init() {
        super.init(frame: NSRect(x: 0, y: 0, width: Self.side, height: Self.side))
        wantsLayer = true
        layer?.addSublayer(shape)
        // A change of state (dot to ring, blue to grey) is immediate, as the
        // eye's: Off and Reduce Motion mean no movement at all.
        shape.actions = RunMarkLayers.noImplicitActions
        identifier = Self.identifier(for: role)
        setAccessibilityElement(false)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    override var intrinsicContentSize: NSSize { NSSize(width: Self.side, height: Self.side) }
    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    #if DEBUG
    var isPulsingForTesting: Bool { shape.animation(forKey: "pulse") != nil }
    var glyphForTesting: Glyph { glyph }
    var maximumFrameRateForTesting: Float { RunMarkLayers.maximumFrameRate([shape]) }
    var hasImplicitActionsForTesting: Bool {
        ["path", "position", "bounds", "fillColor", "strokeColor", "lineWidth", "opacity"].contains { shape.action(forKey: $0) != nil }
    }
    #endif

    func update(glyph: Glyph, color: NSColor, diameter: CGFloat, pulses: Bool) {
        guard self.glyph != glyph || self.color != color || self.diameter != diameter || self.pulses != pulses else { return }
        self.glyph = glyph
        self.color = color
        self.diameter = diameter
        self.pulses = pulses
        redraw()
    }

    override func layout() {
        super.layout()
        redraw()
    }

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        redraw()
    }

    override func windowActivityDidChange() { reconcilePulse() }

    func stop() { shape.removeAnimation(forKey: "pulse") }

    private func redraw() {
        shape.frame = bounds
        let lineWidth: CGFloat = glyph == .ring ? 1.5 : 1
        let outer = glyph == .dot ? diameter : diameter + 1
        let rect = CGRect(x: bounds.midX - outer / 2, y: bounds.midY - outer / 2, width: outer, height: outer)
            .insetBy(dx: glyph == .dot ? 0 : lineWidth / 2, dy: glyph == .dot ? 0 : lineWidth / 2)
        shape.path = CGPath(ellipseIn: rect, transform: nil)
        // A dynamic colour resolves for this view's own appearance.
        var resolved = color.cgColor
        effectiveAppearance.performAsCurrentDrawingAppearance { resolved = color.cgColor }
        shape.fillColor = glyph == .dot ? resolved : nil
        shape.strokeColor = glyph == .dot ? nil : resolved
        shape.lineWidth = glyph == .dot ? 0 : lineWidth
        reconcilePulse()
    }

    private func reconcilePulse() {
        guard pulses, glyph == .dot, windowActivityVisible else {
            shape.removeAnimation(forKey: "pulse")
            return
        }
        guard shape.animation(forKey: "pulse") == nil else { return }
        let pulse = CABasicAnimation(keyPath: "opacity")
        pulse.fromValue = 1.0
        pulse.toValue = 0.45
        pulse.duration = 1.1
        pulse.autoreverses = true
        pulse.repeatCount = .infinity
        pulse.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
        RunMarkLayers.add(pulse, to: shape, forKey: "pulse")
    }
}

struct RunMarkGlyph: NSViewRepresentable {
    let glyph: RunMarkGlyphView.Glyph
    var tone: RunMark.Tone = .live
    var pulses = false
    var diameter: CGFloat = 7
    var role = RunMarkGlyphView.Role.plan
    @AppStorage(EyeAnimation.preferenceKey) private var storedAnimation = EyeAnimation.lively.rawValue
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.colorSchemeContrast) private var contrast

    func makeNSView(context: Context) -> RunMarkGlyphView { RunMarkGlyphView() }

    func updateNSView(_ view: RunMarkGlyphView, context: Context) {
        if view.role != role { view.role = role }
        let lively = EyeAnimation.stored(storedAnimation).effective(reduceMotion: reduceMotion) == .lively
        view.update(glyph: glyph,
            color: RunMarkPalette.nativeColor(tone, increasedContrast: contrast == .increased),
            diameter: diameter, pulses: pulses && lively)
    }

    func sizeThatFits(_ proposal: ProposedViewSize, nsView: RunMarkGlyphView, context: Context) -> CGSize? {
        CGSize(width: RunMarkGlyphView.side, height: RunMarkGlyphView.side)
    }

    static func dismantleNSView(_ view: RunMarkGlyphView, coordinator: ()) { view.stop() }
}

// MARK: - Model state

/// Beside the model's name: a hollow grey circle while the model is cold, a
/// blue ring while it is warm, and a filled blue dot while it is busy. The
/// words stay in the tooltip, for VoiceOver and in the model menu.
enum ModelStateMark: String, Equatable, Sendable {
    case cold, loading, warm, busy

    var glyph: RunMarkGlyphView.Glyph {
        switch self {
        case .cold, .loading: .hollow
        case .warm: .ring
        case .busy: .dot
        }
    }

    var tone: RunMark.Tone { self == .cold || self == .loading ? .neutral : .live }

    var label: String {
        switch self {
        case .cold: String(localized: "Cold")
        case .loading: String(localized: "Loading")
        case .warm: String(localized: "Warm")
        case .busy: String(localized: "Busy")
        }
    }

    static func resolve(isLoading: Bool, isSelectedModelLoaded: Bool, isGenerating: Bool) -> Self {
        if isLoading { return .loading }
        guard isSelectedModelLoaded else { return .cold }
        return isGenerating ? .busy : .warm
    }
}

struct ModelStateMarkView: View {
    let state: ModelStateMark

    var body: some View {
        RunMarkGlyph(glyph: state.glyph, tone: state.tone, pulses: state == .busy, role: .model)
            .frame(width: RunMarkGlyphView.side, height: RunMarkGlyphView.side)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(state.label)
            .accessibilityAddTraits(.isImage)
            .help(state.label)
    }
}

// MARK: - Plan

/// The share of plan steps that are done, shown as a 2 pt line on the
/// composer's top edge.
struct PlanProgressLineModel: Equatable, Sendable {
    enum Tone: Equatable, Sendable { case active, idle, failed }

    let completed: Int
    let total: Int
    let tone: Tone

    var fraction: Double {
        total > 0 ? min(1, max(0, Double(completed) / Double(total))) : 0
    }

    var accessibilityLabel: String {
        String(localized: "\(completed) of \(total) plan steps done")
    }
}

enum PlanProgressLinePolicy {
    /// No plan, no line. The icon's blue while the model works or the run
    /// waits for a tool or the user, grey when it rests or has finished, red
    /// when it stopped with an error.
    static func model(tasks: [AgentRuntime.TaskItem], mark: RunMark?) -> PlanProgressLineModel? {
        guard !tasks.isEmpty else { return nil }
        let tone: PlanProgressLineModel.Tone
        if let mark, mark.isActive { tone = .active }
        else if mark == .failed { tone = .failed }
        else { tone = .idle }
        return .init(completed: tasks.filter { $0.status == .done }.count, total: tasks.count, tone: tone)
    }
}

struct PlanProgressLine: View {
    let model: PlanProgressLineModel
    @Environment(\.colorSchemeContrast) private var contrast

    private var fill: Color {
        switch model.tone {
        case .active: RunMarkPalette.color(.live, increasedContrast: contrast == .increased)
        case .idle: RunMarkPalette.color(.neutral, increasedContrast: contrast == .increased)
        case .failed: LLMiniUI.danger
        }
    }

    var body: some View {
        // A render transform, not a measured width: the line never asks the
        // composer for its geometry.
        Rectangle().fill(LLMiniUI.line)
            .overlay(alignment: .leading) {
                Rectangle().fill(fill)
                    .scaleEffect(x: model.fraction, y: 1, anchor: .leading)
            }
            .frame(height: 2)
            .frame(maxWidth: .infinity)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(model.accessibilityLabel)
            .accessibilityIdentifier("composer.planProgress")
            .conversationGeometrySurface("plan-progress")
    }
}

/// The mark in front of one plan step.
enum PlanStepMark: Equatable, Sendable {
    enum Shape: Equatable, Sendable { case dot, ring }
    case done
    /// The one step the run is at. It mirrors the run: a blue dot while the
    /// model works, a blue ring while the run waits for a tool or the user,
    /// grey when nothing is going on.
    case current(Shape, RunMark.Tone)
    case pending
}

enum PlanListPolicy {
    /// An open plan shows this many steps around the current one; "Show all"
    /// shows the rest.
    static let windowSize = 5
    /// With every step shown, a plan of more than this many steps scrolls
    /// inside a bounded box.
    static let unboundedRowLimit = 8
    static let boundedHeight: CGFloat = 216

    /// The steps an open plan shows before "Show all": the current step with
    /// two steps before it and two after, moved inwards at either end. With
    /// no current step it is the first step that is not done, and for a plan
    /// that is all done, its last steps.
    static func window(for tasks: [AgentRuntime.TaskItem], size: Int = windowSize) -> Range<Int> {
        guard size > 0, tasks.count > size else { return 0..<tasks.count }
        let anchor = tasks.firstIndex { $0.status == .running }
            ?? tasks.firstIndex { $0.status != .done }
            ?? tasks.count - 1
        let lower = min(max(0, anchor - size / 2), tasks.count - size)
        return lower..<(lower + size)
    }

    /// One step is current: the first one the plan marks as running. A plan
    /// saved by an earlier build may mark several; the others read as pending.
    static func marks(for tasks: [AgentRuntime.TaskItem], runMark: RunMark?) -> [PlanStepMark] {
        var hasCurrent = false
        return tasks.map { task in
            switch task.status {
            case .done:
                return .done
            case .running where !hasCurrent:
                hasCurrent = true
                return current(runMark)
            case .running, .pending, .blocked:
                return .pending
            }
        }
    }

    static func current(_ runMark: RunMark?) -> PlanStepMark {
        guard let runMark else { return .current(.dot, .neutral) }
        switch runMark {
        case .working: return .current(.dot, .live)
        case .waitingForTool, .waitingForUser: return .current(.ring, .live)
        case .failed: return .current(.dot, .error)
        case .waiting, .paused, .done, .stopped: return .current(.dot, .neutral)
        }
    }
}

struct PlanStepMarkView: View {
    let mark: PlanStepMark
    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        Group {
            switch mark {
            case .done:
                Image(systemName: "checkmark").font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(RunMarkPalette.mutedText(increasedContrast: contrast == .increased))
            case .current(let shape, let tone):
                RunMarkGlyph(glyph: shape == .ring ? .ring : .dot, tone: tone,
                             pulses: shape == .dot && tone == .live, role: .plan)
            case .pending:
                RunMarkGlyph(glyph: .hollow, tone: .neutral, role: .plan)
            }
        }
        .frame(width: RunMarkGlyphView.side, height: RunMarkGlyphView.side)
        .accessibilityHidden(true)
    }
}
