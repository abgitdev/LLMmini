import AppKit
import SwiftUI
import XCTest
@testable import LLMini

/// A root view in a window that is never ordered on screen. The window says
/// it is visible, so marks and live labels behave as they do for the user.
@MainActor
final class DesignHost {
    let window: NSWindow
    let view: NSHostingView<AnyView>

    init<V: View>(_ root: V, width: CGFloat, height: CGFloat, dark: Bool = true) {
        view = NSHostingView(rootView: AnyView(root.environment(\.inspectsConversationGeometry, true)
            .environment(\.colorScheme, dark ? .dark : .light)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .background(LLMiniUI.surfaceBase)))
        window = N30OffscreenWindow.make(width: width, height: height, dark: dark)
        window.contentView = view
        resize(width: width, height: height)
    }

    func resize(width: CGFloat, height: CGFloat) {
        window.setContentSize(CGSize(width: width, height: height))
        view.frame = CGRect(x: 0, y: 0, width: width, height: height)
    }

    func layout() { view.layoutSubtreeIfNeeded(); window.displayIfNeeded() }

    /// Lets SwiftUI take a state change, then lays the window out again.
    func turn(_ seconds: TimeInterval = 0.03) {
        layout()
        RunLoop.current.run(until: Date(timeIntervalSinceNow: seconds))
        layout()
    }

    func close() { window.contentView = nil; window.close() }

    var views: [NSView] {
        func descendants(_ root: NSView) -> [NSView] { root.subviews.flatMap { [$0] + descendants($0) } }
        return descendants(view)
    }

    func frames(_ id: String) -> [CGRect] {
        views.filter { $0.identifier?.rawValue == "conversation.geometry." + id }
            .map { view.convert($0.bounds, from: $0) }
    }

    /// `first` is nearer the top of the window than `second`, whichever way the view's y axis runs.
    func isAbove(_ first: CGRect, _ second: CGRect) -> Bool {
        view.isFlipped ? first.minY < second.minY : first.minY > second.minY
    }

    /// The surface's frame, or nil when it is absent or takes no room.
    func frame(_ id: String) -> CGRect? {
        frames(id).first { $0.width > 0.5 && $0.height > 0.5 }
    }

    /// Two pixels per point whatever display the machine has.
    func png(of rect: CGRect? = nil) throws -> Data {
        let rect = (rect ?? view.bounds).intersection(view.bounds).integral
        let bitmap = try XCTUnwrap(NSBitmapImageRep(bitmapDataPlanes: nil,
            pixelsWide: Int(rect.width * 2), pixelsHigh: Int(rect.height * 2), bitsPerSample: 8,
            samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
            bytesPerRow: 0, bitsPerPixel: 0))
        bitmap.size = rect.size
        view.cacheDisplay(in: rect, to: bitmap)
        return try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
    }

    /// `.local/verification/<folder>` of this clone: the pictures the lead looks at.
    static func output(_ folder: String, file: StaticString = #filePath) throws -> URL {
        let root = URL(fileURLWithPath: "\(file)").deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/" + folder, isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }
}

/// The order in which the composer's controls give way, on numbers alone.
final class ComposerRowArrangementTests: XCTestCase {
    /// A control as the row sees it: the widths of its forms, widest first.
    /// `flexibleFrom` marks a form that takes any width from that minimum up
    /// to the form before it.
    private struct Control {
        enum Form { case fixed(CGFloat), flexible(minimum: CGFloat) }
        var role: ComposerControlRole
        var forms: [Form]
        var trailing = false
        /// The control sits in a frame that fills the room it is offered.
        var fillsOffer = false

        var ideal: CGFloat {
            if case .fixed(let width)? = forms.first { return width }
            return 0
        }

        func fit(_ offer: CGFloat) -> CGFloat {
            var taken: CGFloat = 0
            var found = false
            for form in forms {
                switch form {
                case .fixed(let width) where width <= offer: taken = width; found = true
                case .flexible(let minimum) where minimum <= offer: taken = min(offer, ideal); found = true
                default: continue
                }
                break
            }
            if !found, let last = forms.last {
                switch last {
                case .fixed(let width): taken = width
                case .flexible(let minimum): taken = minimum
                }
            }
            return fillsOffer ? max(taken, min(offer, ideal)) : taken
        }

        var item: ComposerRowLayout.Item {
            .init(role: role, ideal: ideal, minimum: fit(0), isTrailing: trailing)
        }
    }

    // The populated composer row contains + Agent, Full access, the folder, Medium · 4K ‖ 11.5K / 128K, the model, steer + queue + Stop.
    private func row(model: [Control.Form] = [.fixed(165), .flexible(minimum: 76), .fixed(14)],
                     access: [Control.Form] = [.fixed(89), .fixed(13)],
                     actions: CGFloat = 96) -> [Control] {
        [Control(role: .add, forms: [.fixed(28)]),
         Control(role: .mode, forms: [.fixed(35), .flexible(minimum: 12)]),
         Control(role: .access, forms: access),
         Control(role: .project, forms: [.fixed(135), .flexible(minimum: 61), .fixed(16)], fillsOffer: true),
         Control(role: .reasoning, forms: [.fixed(76), .fixed(50), .fixed(0)]),
         Control(role: .context, forms: [.fixed(75), .fixed(31), .fixed(0)], trailing: true),
         Control(role: .model, forms: model, trailing: true),
         Control(role: .actions, forms: [.fixed(actions)], trailing: true)]
    }

    private func arrange(_ controls: [Control], _ width: CGFloat) -> ComposerRowLayout.Arrangement {
        ComposerRowLayout.arrange(controls.map(\.item), width: width) { controls[$0].fit($1) }
    }

    func testAWideRowKeepsEveryLabelWholeAndPutsTheTrailingControlsAtTheEdge() {
        let controls = row()
        let result = arrange(controls, 900)
        XCTAssertEqual(result.widths, controls.map(\.ideal))
        XCTAssertEqual(result.spacing, ComposerControlMetrics.spacing)
        let placement = ComposerRowLayout.place(result, heights: controls.map { $0.role == .actions ? 30 : 28 },
            trailing: controls.map(\.trailing), width: 900)
        XCTAssertEqual(placement.height, 30)
        XCTAssertEqual(placement.frames[0].minX, 0)
        XCTAssertEqual(placement.frames[1].minX, 40)
        XCTAssertEqual(placement.frames[7].maxX, 900, accuracy: 0.01)
        XCTAssertEqual(placement.frames[5].minX, 900 - 75 - 165 - 96 - 24, accuracy: 0.01, "What is left over separates the two groups")
        XCTAssertEqual(placement.frames[1].minY, 1, "A 28 pt control is centred on the 30 pt row")
    }

    /// Narrowing the row one point at a time: each control leaves its whole
    /// form, and reaches its smallest one, in the documented order.
    func testTheControlsGiveWayInTheDocumentedOrder() {
        let controls = row()
        let ideal = controls.map(\.ideal)
        var firstChange = [ComposerControlRole: CGFloat](), smallest = [ComposerControlRole: CGFloat]()
        var tightAt: CGFloat?
        var previous = ideal
        for width in stride(from: CGFloat(900), through: 200, by: -1) {
            let result = arrange(controls, width)
            for (index, control) in controls.enumerated() {
                if result.widths[index] < ideal[index] - 0.5, firstChange[control.role] == nil { firstChange[control.role] = width }
                if result.widths[index] <= control.fit(0) + 0.5, smallest[control.role] == nil { smallest[control.role] = width }
                // The model's name takes what another control has just left, and reasoning and
                // the context reading may return once the name has gone; nothing else ever grows.
                if ![.model, .reasoning, .context].contains(control.role) {
                    XCTAssertLessThanOrEqual(result.widths[index], previous[index] + 0.5, "\(control.role) grew while the row narrowed to \(width)")
                }
            }
            if result.spacing < ComposerControlMetrics.spacing, tightAt == nil { tightAt = width }
            previous = result.widths
            // The fixed controls never change.
            XCTAssertEqual(result.widths[0], 28); XCTAssertEqual(result.widths[7], 96)
            if width >= 250 { XCTAssertLessThanOrEqual(result.occupied, width + 0.5, "The row fits at \(width)") }
        }
        func changed(_ role: ComposerControlRole) -> CGFloat { firstChange[role] ?? -1 }
        func gone(_ role: ComposerControlRole) -> CGFloat { smallest[role] ?? -1 }
        // 2: the project first, down to its icon, before anything else changes.
        XCTAssertGreaterThan(changed(.project), changed(.reasoning))
        XCTAssertGreaterThanOrEqual(gone(.project), changed(.reasoning))
        // 4, 5, 6: reasoning drops its limit, then the context reading, then access.
        XCTAssertGreaterThan(changed(.reasoning), changed(.context))
        XCTAssertGreaterThan(changed(.context), changed(.access))
        // 6: only then is the model's name cut.
        XCTAssertGreaterThan(changed(.access), changed(.model))
        // 7: the tighter spacing comes once the name is down to what still reads as a name.
        XCTAssertLessThan(try XCTUnwrap(tightAt), changed(.model))
        // 8, 9, 11: reasoning leaves, then the context reading, then the model's name.
        XCTAssertGreaterThan(gone(.reasoning), gone(.context))
        XCTAssertGreaterThan(gone(.context), gone(.model))
        XCTAssertLessThanOrEqual(gone(.reasoning), try XCTUnwrap(tightAt))
        // 12: the mode is the last to be cut.
        XCTAssertLessThan(changed(.mode), gone(.model))
    }

    func testEachStepStopsAsSoonAsTheRowFits() {
        let controls = row()
        let whole = arrange(controls, 900).occupied
        // A few points short: the project's name is cut by what is missing and nothing else changes.
        var result = arrange(controls, whole - 10)
        XCTAssertEqual(result.widths[3], 125, accuracy: 0.01)
        XCTAssertEqual(result.widths.enumerated().filter { $0.offset != 3 }.map(\.element),
                       controls.enumerated().filter { $0.offset != 3 }.map { $0.element.ideal })
        // Less than a readable name is left: the icon alone, and the rest still whole.
        result = arrange(controls, whole - 90)
        XCTAssertEqual(result.widths[3], 16)
        XCTAssertEqual(result.widths[4], 76); XCTAssertEqual(result.widths[6], 165)
        // The next step is reasoning without its limit.
        result = arrange(controls, whole - 119 - 5)
        XCTAssertEqual(result.widths[3], 16); XCTAssertEqual(result.widths[4], 50)
        XCTAssertEqual(result.widths[5], 75, "The context reading is still whole")
    }

    func testAModelNameIsCutOnlyAfterTheOtherLabelsHaveGivenWay() {
        // A 60-character name: the label never takes more than its 320 pt.
        let controls = row(model: [.fixed(ComposerControlMetrics.maximumModelWidth), .flexible(minimum: 76), .fixed(14)])
        let whole = controls.map(\.ideal).reduce(0, +) + 7 * ComposerControlMetrics.spacing
        var result = arrange(controls, whole - 100)
        XCTAssertEqual(result.widths[6], 320, "The model keeps its name")
        XCTAssertEqual(result.widths[3], 16, "The project gave way first")
        XCTAssertEqual(result.widths[4], 76, "Reasoning is still whole")
        // Project, reasoning, the context reading and access have given way: now the name is cut.
        result = arrange(controls, whole - 119 - 26 - 44 - 76 - 50)
        XCTAssertEqual(result.widths[2...5], [13, 16, 50, 31])
        XCTAssertEqual(result.widths[6], 270, accuracy: 0.01)
        XCTAssertEqual(result.spacing, ComposerControlMetrics.spacing)
    }

    func testWhatAStepLeavesOverGoesBackToTheModelsNameAndThenToAControlThatLeft() {
        let controls = row()
        // 455 pt hold the row with the 8 pt spacing and a readable name; one point less and reasoning leaves.
        var result = arrange(controls, 455)
        XCTAssertEqual(result.spacing, ComposerControlMetrics.tightSpacing)
        XCTAssertEqual(result.widths[4], 50); XCTAssertEqual(result.widths[6], 130, accuracy: 0.01)
        result = arrange(controls, 454)
        XCTAssertEqual(result.widths[4], 0, "Reasoning left the row")
        XCTAssertEqual(result.widths[6], 165, accuracy: 0.01, "Its room went to the model's name, which is whole again")
        result = arrange(controls, 420)
        XCTAssertEqual(result.widths[6], 130 + 23, accuracy: 0.01)
        XCTAssertEqual(result.occupied, 420, accuracy: 0.01)
        // The mark alone: what is left over cannot hold a name, so the context reading returns.
        result = arrange(controls, 300)
        XCTAssertEqual(result.widths[6], 14)
        XCTAssertEqual(result.widths[5], 31, "The context reading is back")
        XCTAssertEqual(result.widths[4], 0, "Reasoning does not fit beside it")
        XCTAssertLessThanOrEqual(result.occupied, 300)
        // Narrower still, the reading has no room either.
        result = arrange(controls, 270)
        XCTAssertEqual(result.widths[4...6], [0, 0, 14])
        // A whole name takes no more than itself.
        result = arrange(controls, 700)
        XCTAssertEqual(result.widths[6], 165)
    }

    func testAccessWithoutATriangleIsCutNoShorterThanAPhraseUntilTheLastResort() {
        // A long access name with "· No commands" (the folder mode was
        // "Work freely in the project folder" before 23 Nov).
        let controls = row(access: [.fixed(330), .fixed(230), .flexible(minimum: 12)], actions: 30)
        var result = arrange(controls, 560)
        XCTAssertEqual(result.widths[3], 16, "The project gave way first")
        XCTAssertGreaterThanOrEqual(result.widths[2], ComposerControlMetrics.minimumPhraseWidth)
        XCTAssertLessThan(result.widths[2], 230)
        XCTAssertEqual(result.widths[6], 165, "The model's name is still whole")
        result = arrange(controls, 300)
        XCTAssertEqual(result.widths[2], ComposerControlMetrics.minimumPhraseWidth, accuracy: 0.01)
        XCTAssertLessThanOrEqual(result.occupied, 300.5)
    }

    func testTheNarrowestPaneStillHoldsOneRowWithEveryRunControl() {
        // 276 pt: the chat pane's minimum of 340 pt less the column's and the composer's insets.
        let width = ConversationPaneWidthPolicy.chatPaneMinimumWidth - 2 * ConversationLayoutMetrics.gutter(for: 340)
            - 2 * ConversationLayoutMetrics.surfaceInset
        XCTAssertEqual(width, 276)
        for actions: CGFloat in [30, 68, 96] {
            let controls = row(actions: actions)
            let result = arrange(controls, width)
            XCTAssertLessThanOrEqual(result.occupied, width + 0.5, "actions \(actions)")
            XCTAssertEqual(result.widths[0], 28); XCTAssertEqual(result.widths[7], actions)
            XCTAssertEqual(result.widths[1], 35, "The mode is whole")
            XCTAssertGreaterThanOrEqual(result.widths[6], 14, "The model keeps at least its mark")
            let placement = ComposerRowLayout.place(result, heights: controls.map { $0.role == .actions ? 30 : 28 },
                trailing: controls.map(\.trailing), width: width)
            XCTAssertEqual(placement.height, 30)
            let shown = placement.frames.filter { $0.width > 0 }
            for (before, after) in zip(shown, shown.dropFirst()) {
                XCTAssertGreaterThanOrEqual(after.minX, before.maxX + ComposerControlMetrics.tightSpacing - 0.01)
            }
            XCTAssertLessThanOrEqual(shown.last?.maxX ?? 0, width + 0.5)
        }
    }

    func testAControlThatIsAbsentTakesNoRoomAndNoSpacing() {
        let controls = [Control(role: .add, forms: [.fixed(28)]), Control(role: .app, forms: [.fixed(0)]),
                        Control(role: .mode, forms: [.fixed(35)]), Control(role: .actions, forms: [.fixed(30)], trailing: true)]
        let result = arrange(controls, 300)
        XCTAssertEqual(result.occupied, 28 + 35 + 30 + 2 * ComposerControlMetrics.spacing)
        let placement = ComposerRowLayout.place(result, heights: [28, 0, 28, 30], trailing: controls.map(\.trailing), width: 300)
        XCTAssertEqual(placement.frames[2].minX, 40)
        XCTAssertEqual(placement.frames[1], .zero)
        XCTAssertEqual(placement.frames[3].maxX, 300)
        XCTAssertEqual(ComposerRowLayout.arrange([], width: 300) { _, _ in 0 }.occupied, 0)
    }

    func testTheFormsOfALabelFollowItsRole() {
        typealias Words = ComposerTextControlLabel
        XCTAssertEqual(Words.forms(role: .project, title: "Calc", compactTitle: nil, hasIcon: true),
            [.words("Calc"), .shortened("Calc", minimum: ComposerControlMetrics.minimumNameWidth), .iconOnly])
        XCTAssertEqual(Words.forms(role: .reasoning, title: "Medium · 4K", compactTitle: "Medium", hasIcon: false),
            [.words("Medium · 4K"), .words("Medium"), .hidden])
        XCTAssertEqual(Words.forms(role: .reasoning, title: "Medium", compactTitle: "Medium", hasIcon: false),
            [.words("Medium"), .hidden], "A short form equal to the whole one is not a form")
        XCTAssertEqual(Words.forms(role: .access, title: "Full access · No commands", compactTitle: nil, hasIcon: true),
            [.words("Full access · No commands"), .words("Full access"), .iconOnly])
        XCTAssertEqual(Words.forms(role: .access, title: "Ask", compactTitle: nil, hasIcon: false),
            [.words("Ask"), .shortened("Ask", minimum: ComposerControlMetrics.minimumWordWidth)])
        XCTAssertEqual(Words.forms(role: .mode, title: "Agent · x", compactTitle: nil, hasIcon: false),
            [.words("Agent · x"), .shortened("Agent · x", minimum: ComposerControlMetrics.minimumWordWidth)],
            "Only access is split at its separator")
        XCTAssertEqual(ComposerControlRole(itemID: "thinking"), .reasoning)
        XCTAssertEqual(ComposerControlRole(itemID: "project"), .project)
        XCTAssertEqual(ComposerControlRole(itemID: "something else"), .other)
        XCTAssertEqual(ContextMeterPresentation(usedTokens: 8_400, contextLimit: 131_072).composerUsedLabel, "8.4K")
        XCTAssertNil(ContextMeterPresentation(usedTokens: 0, contextLimit: 131_072).composerUsedLabel)
    }
}

/// The real composer with its real controls, at every width a window allows.
@MainActor
final class ComposerOneRowTests: XCTestCase {
    private struct Catalog: ModelCatalogScanning {
        let model: DiscoveredModel
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: [model]) }
    }

    enum Access: String, CaseIterable { case ask, askNoCommands, full }
    enum Run: String, CaseIterable {
        /// Nothing runs and the model is not in memory: Send.
        case idleCold
        /// Nothing runs and the model is in memory: Send.
        case idleWarm
        /// A run that cannot be corrected: the queue button and Stop.
        case running
        /// A run that can be corrected: the correction, the queue menu and Stop.
        case steerable

        var isRunning: Bool { self == .running || self == .steerable }
    }

    static let shortName = "Qwen3.6-35B-A3B-4bit"
    static let longName = "Qwen3.8-27B-Coder390-4.50bpw-fp16"
    static let otherName = "Agents-A1-4bit"
    static let sixtyCharacterName = "Qwen3.8-27B-Coder390-Instruct-Abliterated-4.50bpw-fp16-mlx-A"

    @MainActor
    private struct Fixture {
        let store: ChatStore
        let thread: ChatThread
        let library: ModelLibrary
        let runtime: RuntimeCoordinator
        let draft = ComposerDraft()

        func field(_ run: Run, used: Int) -> some View {
            var field = PromptField(isGenerating: run.isRunning, isModelLoaded: run != .idleCold, isInputEnabled: true,
                disabledPlaceholder: "", supportsImages: true, supportsVideo: false, attachmentsEnabled: true,
                maximumPromptBytes: ChatContentPolicy.maxUserPromptBytes, queuedTurns: [],
                onSend: { _, _, _, _ in true }, onQueue: { _, _, _, _, _, _ in true },
                onRemoveQueuedTurn: { _ in }, onStop: {}, draft: draft)
            field.canSteerCurrentRun = run == .steerable
            field.selectedModelAvailable = true
            field.selectedModelIsLoaded = run != .idleCold
            field.contextMeter = .init(usedTokens: used, contextLimit: 131_072)
            // The controls `ConversationView` gives the composer, in its order.
            field.leadingItems = [
                .init("mode", ComposerModeControl(thread: thread, isGenerating: run.isRunning)),
                .init("access", TaskAccessMenu(thread: thread, isGenerating: run.isRunning, onChooseProject: {})),
                .init("app", ConnectedAppControl(thread: thread, isGenerating: run.isRunning)),
                .init("project", ProjectControl(thread: thread, isGenerating: run.isRunning,
                    projectRebindRequest: .constant(nil), showsConnectedApp: false)),
                .init("thinking", ComposerThinkingSlot(thread: thread, isGenerating: run.isRunning)),
            ]
            field.trailingItems = [.init("model", ComposerModelControl(thread: thread,
                isGenerating: run.isRunning, showsThinking: false))]
            return field.environment(runtime).environment(library).environment(store)
        }
    }

    /// Uses "Medium · 4K" until the returned closure restores the previous value.
    private func useFourKReasoningLimit() -> () -> Void {
        let prior = UserDefaults.standard.volatileDomain(forName: UserDefaults.argumentDomain)
        UserDefaults.standard.setVolatileDomain(prior.merging([ReasoningBudgetPolicy.limitKey: 4_096]) { _, new in new },
            forName: UserDefaults.argumentDomain)
        return { UserDefaults.standard.setVolatileDomain(prior, forName: UserDefaults.argumentDomain) }
    }

    private func makeFixture(model name: String, quantization: String? = nil, project: String = "Qwen 3.6 Calc test",
                             access: Access, warm: Bool) async throws -> Fixture {
        let store = try ChatStore(unavailableReason: "Composer one-row fixture")
        let thread = try store.createThread(mode: .temporary)
        thread.thinkingEnabled = true
        thread.reasoningStrength = .medium
        let root = TestFixtureDirectory.root.appendingPathComponent("one-row-\(UUID().uuidString.prefix(8))")
        let folder = root.appendingPathComponent(project)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        thread.projectPath = folder.path
        let status = ProjectFolderSelection.status(folder.path, publishesPresentation: false)
        XCTAssertNotNil(status.path)
        ProjectFolderPresentation.shared.replaceFromAdmission(folder.path, status: status)
        ProjectAccessPolicy.apply(access == .full ? .allowCommands : .askBeforeChanges, to: thread)
        thread.commandsDisabledStorage = access == .askNoCommands ? true : nil
        XCTAssertTrue(thread.agentMode)
        let model = DiscoveredModel(name: name, inspection: .init(
            canonicalURL: root.appendingPathComponent("model"), format: .mlxSafetensors,
            architecture: "qwen3_5_text", quantizationLabel: quantization, kind: .llm,
            capabilities: .init(contextWindow: 131_072, toolCalling: .declared, thinkingControl: .declared,
                reasoningEffortControl: .declared, reasoningStrengths: [.low, .medium, .high]),
            weightLayout: .single("model.safetensors"), sizeBytes: 80_000_000, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(model: model))
        await library.scan()
        library.selectedModelID = model.id
        let runtime = RuntimeCoordinator()
        if warm { runtime.engine._installLoadedMetadataForTesting(model, tokensPerSecond: 30, simulatesLoadedContainer: true) }
        return Fixture(store: store, thread: thread, library: library, runtime: runtime)
    }

    /// The controls of the row, in order, by the surface that measures each.
    private static let items = ["composer-add", "composer-item-mode", "composer-item-access", "composer-item-app",
                                "composer-item-project", "composer-item-thinking", "composer-context",
                                "composer-item-model", "composer-actions"]
    /// The controls that take room another control has left.
    private static let takesSpareRoom: Set<String> = ["composer-item-model", "composer-item-thinking", "composer-context"]
    /// A surface inside a control, and the control it must stay inside.
    private static let contained = [("composer-mode", "composer-item-mode"), ("project-select", "composer-item-project"),
                                    ("composer-thinking", "composer-item-thinking"), ("composer-model-slot", "composer-item-model"),
                                    ("composer-model-label", "composer-item-model"), ("composer-model-state", "composer-item-model"),
                                    ("composer-send", "composer-actions"), ("composer-stop", "composer-actions"),
                                    ("composer-follow-up", "composer-actions")]

    private func widths(_ host: DesignHost) -> [String: CGFloat] {
        Dictionary(uniqueKeysWithValues: Self.items.map { ($0, host.frame($0)?.width ?? 0) })
    }

    /// One row, every control inside it, none over another, none cut off.
    /// `whole` holds the widths of the controls with all the room they want:
    /// the add button and the round buttons keep theirs at every width.
    private func assertOneRow(_ host: DesignHost, _ name: String, run: Run, whole: [String: CGFloat]? = nil,
                              file: StaticString = #filePath, line: UInt = #line) throws {
        let controls = try XCTUnwrap(host.frame("composer-controls"), name, file: file, line: line)
        let composer = try XCTUnwrap(host.frame("composer"), name, file: file, line: line)
        XCTAssertEqual(controls.height, ComposerControlMetrics.actionSize, accuracy: 0.5,
            "\(name): the controls take one row", file: file, line: line)
        XCTAssertTrue(composer.insetBy(dx: -0.5, dy: -0.5).contains(controls), "\(name): \(controls) in \(composer)", file: file, line: line)
        var shown: [(String, CGRect)] = []
        for id in Self.items {
            guard let frame = host.frame(id) else { continue }
            shown.append((id, frame))
            XCTAssertTrue(controls.insetBy(dx: -1, dy: -1).contains(frame),
                "\(name): \(id) \(frame) leaves the row \(controls)", file: file, line: line)
            XCTAssertLessThanOrEqual(frame.height, ComposerControlMetrics.actionSize + 0.5, "\(name): \(id)", file: file, line: line)
        }
        XCTAssertEqual(shown.map(\.0), shown.sorted { $0.1.minX < $1.1.minX }.map(\.0),
            "\(name): the controls keep their order", file: file, line: line)
        for (before, after) in zip(shown, shown.dropFirst()) {
            XCTAssertGreaterThanOrEqual(after.1.minX, before.1.maxX + ComposerControlMetrics.tightSpacing - 1,
                "\(name): \(before.0) \(before.1) and \(after.0) \(after.1) are too close", file: file, line: line)
        }
        for (inner, outer) in Self.contained {
            guard let outerFrame = host.frame(outer) else { continue }
            for frame in host.frames(inner) where frame.width > 0.5 {
                XCTAssertTrue(outerFrame.insetBy(dx: -1, dy: -1).contains(frame),
                    "\(name): \(inner) \(frame) is cut by \(outer) \(outerFrame)", file: file, line: line)
            }
        }
        // The controls that never change.
        let round = ComposerControlMetrics.actionSize
        XCTAssertGreaterThanOrEqual(host.frame("composer-actions")?.width ?? 0,
            run == .steerable ? 3 * round : run == .running ? 2 * round : round, name, file: file, line: line)
        if let whole {
            for id in ["composer-add", "composer-item-mode", "composer-actions"] {
                XCTAssertEqual(host.frame(id)?.width ?? 0, whole[id] ?? -1, accuracy: 0.5,
                    "\(name): \(id) keeps its width", file: file, line: line)
            }
        }
        XCTAssertEqual(host.frame("composer-actions")?.maxX ?? 0, controls.maxX, accuracy: 1,
            "\(name): Send and Stop end at the trailing edge", file: file, line: line)
        XCTAssertEqual(host.frame("composer-add")?.minX ?? -1, controls.minX, accuracy: 1, name, file: file, line: line)
        // The mode and the model's mark are there at every width.
        XCTAssertNotNil(host.frame("composer-item-mode"), "\(name): the mode", file: file, line: line)
        XCTAssertNotNil(host.frame("composer-model-state"), "\(name): the model's mark", file: file, line: line)
        // Nothing AppKit draws for the composer starts or ends outside it.
        for child in host.views where child.bounds.width > 0 && !child.isHiddenOrHasHiddenAncestor {
            let rect = host.view.convert(child.bounds, from: child)
            guard rect.intersects(controls) else { continue }
            XCTAssertGreaterThanOrEqual(rect.minX, composer.minX - 1, "\(name): \(type(of: child)) \(rect)", file: file, line: line)
            XCTAssertLessThanOrEqual(rect.maxX, composer.maxX + 1, "\(name): \(type(of: child)) \(rect)", file: file, line: line)
        }
    }

    /// The narrowest composer a window allows (a 340 pt chat pane, which is
    /// what the pane keeps beside an open right pane) up to the widest.
    private static let composerWidths: [CGFloat] = [308, 330, 360, 400, 440, 473, 520, 600, 680, 758]

    func testEveryStateFitsOneRowAtEveryWidth() async throws {
        let restoreLimit = useFourKReasoningLimit()
        defer { restoreLimit() }
        XCTAssertEqual(Self.sixtyCharacterName.count, 60)
        XCTAssertEqual(Self.composerWidths.first, ConversationPaneWidthPolicy.chatPaneMinimumWidth
            - 2 * ConversationLayoutMetrics.gutter(for: ConversationPaneWidthPolicy.chatPaneMinimumWidth))
        var report: [String] = []
        let models: [(String, String?)] = [(Self.shortName, nil), (Self.longName, "4bit"), (Self.otherName, nil),
                                           (Self.sixtyCharacterName, "4bit")]
        for (modelIndex, model) in models.enumerated() {
            for (runIndex, run) in Run.allCases.enumerated() {
                // Every model in every run state; the access levels rotate
                // through them, and the long model name runs with all three.
                let accesses = model.0 == Self.longName ? Access.allCases
                    : [Access.allCases[(modelIndex + runIndex) % Access.allCases.count]]
                for access in accesses {
                    let fixture = try await makeFixture(model: model.0, quantization: model.1, access: access,
                        warm: run != .idleCold)
                    let used = run == .idleCold ? 0 : 11_500
                    let host = DesignHost(fixture.field(run, used: used), width: 1_400, height: 220)
                    defer { host.close() }
                    host.turn()
                    let name = "\(model.0) \(access.rawValue) \(run.rawValue)"
                    try assertOneRow(host, name + " 1400", run: run)
                    let ideal = widths(host)
                    var previous = ideal
                    var line = name + ":"
                    for width in Self.composerWidths.reversed() {
                        host.resize(width: width, height: 220)
                        host.turn()
                        try assertOneRow(host, "\(name) \(Int(width))", run: run, whole: ideal)
                        let current = widths(host)
                        // The model's name takes what another control has just left, and reasoning and
                        // the context reading may return once the name has gone; nothing else ever grows.
                        for id in Self.items where !Self.takesSpareRoom.contains(id) {
                            XCTAssertLessThanOrEqual(current[id] ?? 0, (previous[id] ?? 0) + 1,
                                "\(name) \(Int(width)): \(id) grew while the composer narrowed")
                        }
                        previous = current
                        line += " \(Int(width))=[" + Self.items.map { String(Int((current[$0] ?? 0).rounded())) }.joined(separator: " ") + "]"
                    }
                    report.append(line + " ideal=[" + Self.items.map { String(Int((ideal[$0] ?? 0).rounded())) }.joined(separator: " ") + "]")
                }
            }
        }
        XCTAssertGreaterThanOrEqual(report.count, 16)
        let output = try DesignHost.output("composer")
        try (["widths of: " + Self.items.joined(separator: " ")] + report).joined(separator: "\n")
            .write(to: output.appendingPathComponent("widths.txt"), atomically: true, encoding: .utf8)
    }

    /// Every width from the narrowest to the widest, one point at a time, in
    /// the state with the most controls: a run that can be corrected.
    func testNoWidthBetweenTheNarrowestAndTheWidestBreaksTheRow() async throws {
        let restoreLimit = useFourKReasoningLimit()
        defer { restoreLimit() }
        let names: [(String, String?)] = [(Self.shortName, nil), (Self.longName, "4bit")]
        for (model, quantization) in names {
            let fixture = try await makeFixture(model: model, quantization: quantization, access: .full, warm: true)
            let host = DesignHost(fixture.field(.steerable, used: 11_500), width: 1_400, height: 220)
            defer { host.close() }
            host.turn()
            let whole = widths(host)
            host.resize(width: 760, height: 220)
            host.turn()
            var previous = widths(host)
            for width in stride(from: CGFloat(760), through: 308, by: -1) {
                host.resize(width: width, height: 220)
                host.layout()
                try assertOneRow(host, "\(model) \(Int(width))", run: .steerable, whole: whole)
                let current = widths(host)
                for id in Self.items where !Self.takesSpareRoom.contains(id) {
                    XCTAssertLessThanOrEqual(current[id] ?? 0, (previous[id] ?? 0) + 1, "\(model) \(Int(width)): \(id) grew")
                }
                previous = current
            }
        }
    }

    /// The labels give way in the documented order in the real composer too.
    func testTheRealControlsGiveWayInTheDocumentedOrder() async throws {
        let restoreLimit = useFourKReasoningLimit()
        defer { restoreLimit() }
        let fixture = try await makeFixture(model: Self.shortName, access: .full, warm: true)
        let host = DesignHost(fixture.field(.steerable, used: 11_500), width: 1_400, height: 220)
        defer { host.close() }
        host.turn()
        let ideal = widths(host)
        for id in ["composer-item-access", "composer-item-project", "composer-item-thinking", "composer-context", "composer-item-model"] {
            XCTAssertGreaterThan(ideal[id] ?? 0, 20, "\(id) is in the row")
        }
        var changedAt: [String: CGFloat] = [:], hiddenAt: [String: CGFloat] = [:]
        for width in stride(from: CGFloat(900), through: 308, by: -1) {
            host.resize(width: width, height: 220)
            host.layout()
            let current = widths(host)
            for id in Self.items {
                if (current[id] ?? 0) < (ideal[id] ?? 0) - 1, changedAt[id] == nil { changedAt[id] = width }
                if (current[id] ?? 0) < 0.5, (ideal[id] ?? 0) > 0.5, hiddenAt[id] == nil { hiddenAt[id] = width }
            }
        }
        func changed(_ id: String) -> CGFloat { changedAt[id] ?? -1 }
        XCTAssertGreaterThan(changed("composer-item-project"), changed("composer-item-thinking"), "\(changedAt)")
        XCTAssertGreaterThan(changed("composer-item-thinking"), changed("composer-context"), "\(changedAt)")
        XCTAssertGreaterThan(changed("composer-context"), changed("composer-item-access"), "\(changedAt)")
        XCTAssertGreaterThan(changed("composer-item-access"), changed("composer-item-model"), "\(changedAt)")
        XCTAssertGreaterThan(changed("composer-item-model"), 308, "The model's name is cut before the narrowest width")
        XCTAssertNil(changedAt["composer-item-mode"], "The mode is whole at every width")
        XCTAssertNil(changedAt["composer-add"]); XCTAssertNil(changedAt["composer-actions"])
        if let reasoning = hiddenAt["composer-item-thinking"], let context = hiddenAt["composer-context"] {
            XCTAssertGreaterThanOrEqual(reasoning, context, "Reasoning leaves the row before the context reading")
        }
        XCTAssertNil(hiddenAt["composer-item-model"]); XCTAssertNil(hiddenAt["composer-item-project"])
        XCTAssertNil(hiddenAt["composer-item-access"])
    }

    /// Three one-row composer layouts in light and dark appearances.
    func testReferenceRendersFitInOneRow() async throws {
        let restoreLimit = useFourKReasoningLimit()
        defer { restoreLimit() }
        let output = try DesignHost.output("composer")
        struct Shot {
            let name: String, model: String, quantization: String?, project: String
            let access: Access, run: Run, used: Int, width: CGFloat, draft: String
        }
        let shots = [
            // 6.png: a short name in a wide composer.
            Shot(name: "6-short-name-wide", model: Self.shortName, quantization: nil, project: "Qwen 3.6 Calc test",
                 access: .ask, run: .steerable, used: 8_395, width: 758, draft: ""),
            // 16.png: the long name used to drop the model and Send to a second row.
            Shot(name: "16-long-name-idle", model: Self.longName, quantization: "4bit", project: "Qwen Coder calc",
                 access: .askNoCommands, run: .idleCold, used: 0, width: 759, draft: "- Sign toggle."),
            // 7.webp and 8.webp: the right pane open; the model on a second row and the buttons on a third.
            Shot(name: "7-right-pane-open", model: Self.shortName, quantization: nil, project: "Qwen 3.6 Calc test",
                 access: .full, run: .steerable, used: 11_500, width: 473, draft: ""),
            Shot(name: "8-long-name-right-pane-open", model: Self.longName, quantization: "4bit", project: "Qwen 3.6 Calc test",
                 access: .full, run: .steerable, used: 11_500, width: 593, draft: ""),
            Shot(name: "narrowest-long-name-running", model: Self.longName, quantization: "4bit", project: "Qwen 3.6 Calc test",
                 access: .full, run: .steerable, used: 11_500, width: 308, draft: ""),
            Shot(name: "narrowest-short-name-idle", model: Self.shortName, quantization: nil, project: "Qwen 3.6 Calc test",
                 access: .ask, run: .idleWarm, used: 8_395, width: 308, draft: ""),
            Shot(name: "sixty-character-name-wide", model: Self.sixtyCharacterName, quantization: "4bit", project: "Qwen 3.6 Calc test",
                 access: .ask, run: .running, used: 8_395, width: 758, draft: ""),
        ]
        for shot in shots {
            let fixture = try await makeFixture(model: shot.model, quantization: shot.quantization, project: shot.project,
                access: shot.access, warm: shot.run != .idleCold)
            fixture.draft.text = shot.draft
            // The whole label of every control, to compare with.
            let wide = DesignHost(fixture.field(shot.run, used: shot.used).padding(16), width: 1_400, height: 150)
            wide.turn()
            let ideal = widths(wide)
            wide.close()
            for dark in [true, false] {
                let host = DesignHost(fixture.field(shot.run, used: shot.used).padding(16),
                    width: shot.width + 32, height: 150, dark: dark)
                defer { host.close() }
                host.turn()
                host.turn()
                try assertOneRow(host, shot.name, run: shot.run, whole: ideal)
                let current = widths(host)
                switch shot.name {
                case "6-short-name-wide":
                    // As before the change: every label whole.
                    for id in Self.items { XCTAssertEqual(current[id] ?? 0, ideal[id] ?? 0, accuracy: 1, "\(shot.name) \(id)") }
                case "16-long-name-idle":
                    XCTAssertEqual(current["composer-item-model"] ?? 0, ideal["composer-item-model"] ?? 0, accuracy: 1,
                        "The whole 33-character name and its quantization are in the row")
                    XCTAssertEqual(current["composer-item-thinking"] ?? 0, ideal["composer-item-thinking"] ?? 0, accuracy: 1)
                case "7-right-pane-open":
                    XCTAssertEqual(current["composer-item-model"] ?? 0, ideal["composer-item-model"] ?? 0, accuracy: 1,
                        "The model's whole name is in the row beside the open right pane")
                    XCTAssertNotNil(host.frame("composer-context"), "…and the context reading")
                case "8-long-name-right-pane-open":
                    XCTAssertGreaterThanOrEqual(current["composer-item-model"] ?? 0, RunMarkGlyphView.side
                        + ComposerControlMetrics.modelMarkSpacing + ComposerControlMetrics.readableModelNameWidth - 1,
                        "The model shows a readable part of its name")
                case "sixty-character-name-wide":
                    XCTAssertEqual(current["composer-item-model"] ?? 0, ComposerControlMetrics.maximumModelWidth, accuracy: 1,
                        "A 60-character name is cut in the middle at the model's 320 pt")
                default:
                    break
                }
                let frame = try XCTUnwrap(host.frame("composer")).insetBy(dx: -12, dy: -12)
                try host.png(of: frame).write(to: output.appendingPathComponent("\(shot.name)-\(dark ? "dark" : "light").png"))
            }
        }
    }

    /// The model's label in each of its states, in the room of a whole name
    /// and in less.
    func testTheModelLabelNamesLoadingAndFallsBackToItsMark() throws {
        let output = try DesignHost.output("composer")
        for dark in [true, false] {
            let sheet = VStack(alignment: .leading, spacing: 6) {
                ForEach([ModelStateMark.cold, .loading, .warm, .busy], id: \.self) { state in
                    ForEach([CGFloat(360), 200, 120, 60], id: \.self) { width in
                        ModelTriggerLabel(name: Self.longName, quantization: "4bit", state: state)
                            .conversationGeometrySurface("label-\(state.rawValue)-\(Int(width))")
                            .frame(width: width, alignment: .leading)
                    }
                }
                ModelTriggerLabel(name: nil, state: nil).frame(width: 360, alignment: .leading)
            }
            .padding(16)
            let host = DesignHost(sheet, width: 420, height: 640, dark: dark)
            defer { host.close() }
            host.turn()
            for state in [ModelStateMark.cold, .loading, .warm, .busy] {
                let whole = try XCTUnwrap(host.frame("label-\(state.rawValue)-360")).width
                let middle = try XCTUnwrap(host.frame("label-\(state.rawValue)-200")).width
                let short = try XCTUnwrap(host.frame("label-\(state.rawValue)-120")).width
                let mark = try XCTUnwrap(host.frame("label-\(state.rawValue)-60")).width
                XCTAssertLessThanOrEqual(whole, ComposerControlMetrics.maximumModelWidth + 0.5)
                XCTAssertGreaterThan(whole, 250, "\(state): the whole name")
                XCTAssertEqual(middle, 200, accuracy: 1, "\(state): the name is cut to the room it has")
                XCTAssertEqual(mark, RunMarkGlyphView.side, accuracy: 1, "\(state): the mark alone")
                if state == .loading {
                    // The word outlives the name: the mark alone looks like a cold model's.
                    XCTAssertGreaterThan(short, RunMarkGlyphView.side + 20, "A model that is being loaded keeps its word")
                    XCTAssertLessThan(short, 100)
                } else {
                    XCTAssertEqual(short, 120, accuracy: 1, "\(state)")
                }
            }
            try host.png().write(to: output.appendingPathComponent("model-label-forms-\(dark ? "dark" : "light").png"))
        }
    }
}
