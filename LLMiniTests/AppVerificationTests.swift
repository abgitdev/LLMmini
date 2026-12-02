import Carbon.HIToolbox
import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

/// verify_app over a scripted program behind the host seam: no test here starts
/// a program, reads a real window or touches Accessibility (the one physical
/// check at the end is opt-in).
final class AppVerificationTests: XCTestCase {
    // MARK: A scripted program

    enum Event: Equatable, Sendable {
        case press(String, action: String)
        case focus(String)
        case setValue(String, into: String)
        case key(AppVerifyKey)
    }

    typealias Reaction = @Sendable (Event, inout AppVerifyTree, inout AppVerifyProcessState) -> Void

    actor FakeProgram: AppVerificationHost {
        private(set) var events: [Event] = []
        private(set) var launched: [String] = []
        private(set) var stops = 0
        private(set) var readings = 0
        private(set) var focusRestored = 0
        private(set) var stateChecks = 0
        private var tree: AppVerifyTree
        private var state: AppVerifyProcessState = .running
        private var windowChecks = 0
        private let allowed: Bool
        private let launchFailure: String?
        private let windowAfterChecks: Int?
        private let exitBeforeWindow: AppVerifyProcessState?
        private var emptyReadings: Int
        private let outputText: String?
        private let stopSucceeds: Bool
        private let cancelOnPress: Bool
        private let findings: [String]?
        /// The program ends at this state check and stays ended.
        private let exitAtStateCheck: (Int, AppVerifyProcessState)?
        private let react: Reaction

        init(_ tree: AppVerifyTree, allowed: Bool = true, launchFailure: String? = nil, windowAfterChecks: Int? = 0,
             exitBeforeWindow: AppVerifyProcessState? = nil, emptyReadings: Int = 0, output: String? = nil,
             stopSucceeds: Bool = true, cancelOnPress: Bool = false, findings: [String]? = [],
             exitAtStateCheck: (Int, AppVerifyProcessState)? = nil, react: @escaping Reaction = { _, _, _ in }) {
            self.tree = tree
            self.allowed = allowed
            self.launchFailure = launchFailure
            self.windowAfterChecks = windowAfterChecks
            self.exitBeforeWindow = exitBeforeWindow
            self.emptyReadings = emptyReadings
            outputText = output
            self.stopSucceeds = stopSucceeds
            self.cancelOnPress = cancelOnPress
            self.findings = findings
            self.exitAtStateCheck = exitAtStateCheck
            self.react = react
        }

        private func label(_ handle: Int) -> String {
            tree.elements.first { $0.handle == handle }.map(AppVerifyElements.label) ?? "#\(handle)"
        }

        private func apply(_ event: Event) {
            events.append(event)
            react(event, &tree, &state)
        }

        func accessibilityAllowed() -> Bool { allowed }

        func launch(_ target: AppLaunchTarget, workspaceRoot: URL, owner: TerminalBackgroundProcesses.Owner?) throws {
            if let launchFailure { throw POSIXError(.ENOENT, userInfo: [NSLocalizedDescriptionKey: launchFailure]) }
            launched.append(target.executableLabel)
            if let exitBeforeWindow { state = exitBeforeWindow }
        }

        func processState() -> AppVerifyProcessState {
            stateChecks += 1
            if let (check, exit) = exitAtStateCheck, stateChecks >= check { state = exit }
            return state
        }

        func hasWindow() -> Bool {
            windowChecks += 1
            guard let windowAfterChecks else { return false }
            return windowChecks > windowAfterChecks
        }

        func restoreFocus() { focusRestored += 1 }

        func read() -> AppVerifyTree {
            readings += 1
            if emptyReadings > 0 {
                emptyReadings -= 1
                return AppVerifyTree(windows: tree.windows)
            }
            return tree
        }

        func press(_ handle: Int, action: String) -> AppVerifyActionResult {
            apply(.press(label(handle), action: action))
            if cancelOnPress { withUnsafeCurrentTask { $0?.cancel() } }
            // A program that stopped answering cannot confirm the press either.
            return tree.unanswered ? .unconfirmed : .done
        }

        func focus(_ handle: Int) {
            apply(.focus(label(handle)))
            for index in tree.elements.indices { tree.elements[index].focused = tree.elements[index].handle == handle }
        }

        func setValue(_ text: String, on handle: Int) -> AppVerifyActionResult {
            let name = label(handle)
            if let index = tree.elements.firstIndex(where: { $0.handle == handle }) { tree.elements[index].value = text }
            apply(.setValue(text, into: name))
            return .done
        }

        func value(of handle: Int) -> String? { tree.elements.first { $0.handle == handle }?.value }

        func post(_ key: AppVerifyKey) -> AppVerifyActionResult {
            apply(.key(key))
            return .done
        }

        func output() -> String? { outputText }

        func layoutFindings() -> [String]? { findings }

        func stop() -> Bool {
            stops += 1
            return stopSucceeds
        }
    }

    // MARK: Windows to read

    private static func button(_ title: String, detail: String = "", identifier: String = "", handle: Int,
                               enabled: Bool = true) -> AppVerifyElement {
        AppVerifyElement(handle: handle, role: "AXButton", title: title, detail: detail, identifier: identifier,
                         enabled: enabled, actions: ["AXPress"])
    }

    private static func text(_ value: String, handle: Int) -> AppVerifyElement {
        AppVerifyElement(handle: handle, role: "AXStaticText", value: value)
    }

    private static func field(_ placeholder: String, value: String = "", handle: Int, focused: Bool = false,
                              settable: Bool = true) -> AppVerifyElement {
        AppVerifyElement(handle: handle, role: "AXTextField", value: value, placeholder: placeholder,
                         focused: focused, valueSettable: settable)
    }

    private static let chrome = [
        AppVerifyElement(handle: 90, role: "AXButton", subrole: "AXCloseButton", actions: ["AXPress"]),
        AppVerifyElement(handle: 91, role: "AXButton", subrole: "AXMinimizeButton", actions: ["AXPress"]),
        AppVerifyElement(handle: 92, role: "AXButton", subrole: "AXZoomButton", actions: ["AXPress"]),
    ]

    private static func window(_ elements: [AppVerifyElement], title: String = "Adder") -> AppVerifyTree {
        AppVerifyTree(windows: [.init(title: title, handle: 100)], elements: chrome + elements)
    }

    /// A small adding machine: digits, "Plus" (by description), "equals-button"
    /// (by identifier) and a display.
    private static var adder: AppVerifyTree {
        window([
            text("0", handle: 1),
            button("7", handle: 2), button("3", handle: 3),
            button("", detail: "Plus", handle: 4),
            button("", identifier: "equals-button", handle: 5),
        ])
    }

    private static let adderLogic: Reaction = { event, tree, _ in
        guard case .press(let label, _) = event, let display = tree.elements.firstIndex(where: { $0.handle == 1 }) else { return }
        let shown = tree.elements[display].value ?? "0"
        switch label {
        case "7", "3": tree.elements[display].value = shown == "0" || shown.hasSuffix("+") ? (shown.hasSuffix("+") ? shown + label : label) : shown + label
        case "Plus": tree.elements[display].value = shown + "+"
        case "equals-button":
            let terms = shown.split(separator: "+").compactMap { Int($0) }
            tree.elements[display].value = String(terms.reduce(0, +))
        default: break
        }
    }

    private var fast: AgentHarnessConfiguration.VerifyApp {
        var configuration = AgentHarnessConfiguration.VerifyApp()
        configuration.windowWaitSeconds = 0.2
        configuration.pollSeconds = 0.01
        configuration.launchSettleSeconds = 0
        configuration.elementWaitSeconds = 0.05
        configuration.unansweredWaitSeconds = 0.05
        configuration.stepSettleSeconds = 0
        configuration.totalSeconds = 20
        return configuration
    }

    private let target = AppLaunchTarget(executableLabel: ".build/out/Products/Debug/Adder",
                                         executableURL: URL(fileURLWithPath: "/nonexistent/Adder"), displayName: "Adder")

    private func run(_ host: FakeProgram, _ arguments: [String: JSONValue],
                     configuration: AgentHarnessConfiguration.VerifyApp? = nil) async throws -> AppVerifyReport {
        let configuration = configuration ?? fast
        let request = try AppVerifyRequest.parse(["target": .string("Adder")].merging(arguments) { $1 },
                                                 configuration: configuration).get()
        return try await AppVerifier(host: host, configuration: configuration)
            .run(request, target: target, workspaceRoot: URL(fileURLWithPath: "/nonexistent"), owner: nil)
    }

    private func steps(_ items: [[String: JSONValue]]) -> JSONValue { .array(items.map { .object($0) }) }

    /// The first step's error in the result's JSON.
    private func firstError(_ report: AppVerifyReport) throws -> String? {
        let entries = try XCTUnwrap(json(report)["after_actions"] as? [[String: Any]], report.text(fast))
        return entries.first?["error"] as? String
    }

    private func json(_ report: AppVerifyReport, _ configuration: AgentHarnessConfiguration.VerifyApp? = nil) throws -> [String: Any] {
        let text = report.text(configuration ?? fast)
        let object = try JSONSerialization.jsonObject(with: Data(text.utf8))
        return try XCTUnwrap(object as? [String: Any], text)
    }

    // MARK: Clicks

    func testClicksFindTheControlByTitleDescriptionOrIdentifierAndTextsAreReadAfterEachStep() async throws {
        let host = FakeProgram(Self.adder, react: Self.adderLogic)
        let report = try await run(host, ["actions": steps([
            ["click": .string("7")], ["click": .string("Plus")], ["click": .int(3)], ["click": .string("equals-button")],
        ])])
        let events = await host.events
        XCTAssertEqual(events, [.press("7", action: "AXPress"), .press("Plus", action: "AXPress"),
                                .press("3", action: "AXPress"), .press("equals-button", action: "AXPress")])
        XCTAssertTrue(report.succeeded, report.text(fast))
        let result = try json(report)
        XCTAssertEqual(result["launched"] as? Bool, true)
        XCTAssertEqual(result["window"] as? String, "Adder")
        XCTAssertEqual(result["crashed"] as? Bool, false)
        XCTAssertEqual(result["elements"] as? [String], ["7", "3", "Plus", "equals-button"], "window chrome is not the program's")
        XCTAssertEqual(result["static_texts"] as? [String], ["0"])
        XCTAssertEqual(result["errors"] as? [String], [])
        let after = try XCTUnwrap(result["after_actions"] as? [[String: Any]])
        XCTAssertEqual(after.map { $0["static_texts"] as? [String] }, [["7"], ["7+"], ["7+3"], ["10"]])
        XCTAssertEqual(after.map { $0["click"] as? String }, ["7", "Plus", "3", "equals-button"])
        let stops = await host.stops
        XCTAssertEqual(stops, 1, "the program is quit at the end")
        let readings = await host.readings
        XCTAssertEqual(readings, 5, "one reading after the window appears and one after every step")
        let restored = await host.focusRestored
        XCTAssertEqual(restored, 6, "the user's app gets the focus back when the window appears, after the first reading and after every step")
    }

    func testAClickOnAMissingLabelNamesTheLabelsAndRunsNoLaterStep() async throws {
        let host = FakeProgram(Self.adder, react: Self.adderLogic)
        let report = try await run(host, ["actions": steps([["click": .string("8")], ["click": .string("7")]])])
        let events = await host.events
        XCTAssertEqual(events, [], "nothing is pressed once a step fails")
        XCTAssertFalse(report.succeeded)
        let result = try json(report)
        let after = try XCTUnwrap(result["after_actions"] as? [[String: Any]])
        XCTAssertEqual(after.count, 1)
        XCTAssertEqual(after.first?["error"] as? String, "no element labelled \"8\"; labels are: 7, 3, Plus, equals-button")
        XCTAssertEqual(result["errors"] as? [String], ["step 1 failed; the 1 step after it was not run"])
        let stops = await host.stops
        XCTAssertEqual(stops, 1)
        XCTAssertEqual(report.outcome(fast).kind, .failed)
    }

    func testLabelsMatchAcrossCaseSpacingDashesAndTheResultsOwnAnnotations() throws {
        let tree = Self.window([
            Self.button("OK", handle: 1), Self.button("\u{2212}", handle: 2),
            AppVerifyElement(handle: 3, role: "AXCheckBox", title: "Dark  mode", value: "1", actions: ["AXPress"]),
            Self.button("Delete", handle: 4), Self.button("Delete", handle: 5),
            Self.button("Save", handle: 6, enabled: false), Self.text("Result", handle: 7),
        ])
        func pick(_ label: String, index: Int? = nil) throws -> Int {
            try AppVerifyElements.resolve(label, index: index, in: tree, purpose: .press, configuration: fast).get().element.handle
        }
        XCTAssertEqual(try pick("ok"), 1)
        XCTAssertEqual(try pick("-"), 2, "a hyphen names the minus sign a font draws")
        XCTAssertEqual(try pick("dark mode"), 3)
        XCTAssertEqual(try pick("Dark  mode (checkbox: on)"), 3, "a label copied from the result's list")
        XCTAssertEqual(try pick("Delete ×2"), 4)
        XCTAssertEqual(try pick("Delete", index: 2), 5)
        let note = try AppVerifyElements.resolve("Delete", index: nil, in: tree, purpose: .press, configuration: fast).get().note
        XCTAssertEqual(note, "2 elements are labelled \"Delete\"; used the first (add \"index\" to pick another)")
        guard case .failure(let missing) = AppVerifyElements.resolve("Delete", index: 3, in: tree, purpose: .press, configuration: fast) else {
            return XCTFail("a third Delete does not exist")
        }
        XCTAssertTrue(missing.message.contains("only 2 elements are labelled"), missing.message)
        let observation = AppVerifyObservation(tree)
        XCTAssertEqual(AppVerifyObservation.grouped(observation.labels),
                       ["OK", "\u{2212}", "Dark  mode (checkbox: on)", "Delete ×2", "Save (disabled)"])
        XCTAssertEqual(observation.texts, ["Result"])

        // A SwiftUI view with a tap action can be pressed; it is listed only
        // with a label of its own, and its texts stay the window's texts.
        let tappable = AppVerifyElement(handle: 8, role: "AXGroup", actions: ["AXPress"])
        XCTAssertTrue(AppVerifyElements.isControl(tappable))
        XCTAssertFalse(AppVerifyElements.isListed(tappable))
        XCTAssertFalse(AppVerifyElements.ownsItsTexts(tappable))
        var labelled = tappable
        labelled.detail = "Card"
        XCTAssertTrue(AppVerifyElements.isListed(labelled))
        XCTAssertEqual(AppVerifyElements.shownLabel(labelled), "Card (group)")
        XCTAssertTrue(AppVerifyElements.ownsItsTexts(Self.button("OK", handle: 9)))
        var label = Self.text("7", handle: 10)
        label.insideControl = true
        XCTAssertNil(AppVerifyElements.staticText(label), "a button's own label is not a text of the window")
        XCTAssertEqual(AppVerifyElements.shownLabel(AppVerifyElement(handle: 11, role: "AXButton", actions: ["AXPress"])),
                       "(unlabelled button)")
        XCTAssertEqual(AppVerifyElements.shownLabel(AppVerifyElement(handle: 12, role: "AXPopUpButton", title: "Unit",
                                                                     value: "Miles", actions: ["AXPress"])),
                       "Unit (pop-up: Miles)")
    }

    func testDisabledControlsAndPlainTextsAreNotPressed() async throws {
        let tree = Self.window([Self.button("Save", handle: 1, enabled: false), Self.text("Total", handle: 2)])
        let disabled = try await run(FakeProgram(tree), ["actions": steps([["click": .string("Save")]])])
        XCTAssertEqual(try firstError(disabled), "\"Save\" is disabled")
        let host = FakeProgram(tree)
        let plain = try await run(host, ["actions": steps([["click": .string("Total")]])])
        let error = try XCTUnwrap(try firstError(plain))
        XCTAssertTrue(error.hasPrefix("\"Total\" is a static text, not a control that can be pressed; labels are: Save (disabled)"), error)
        let events = await host.events
        XCTAssertEqual(events, [])
    }

    // MARK: Typing and keys

    func testTypingFillsTheFocusedOrTheFirstTextFieldOrTheNamedOne() async throws {
        let tree = Self.window([
            Self.field("Name", handle: 1), Self.field("City", handle: 2, focused: true),
            Self.text("Hello, nobody", handle: 3), Self.button("Greet", handle: 4),
        ])
        let host = FakeProgram(tree) { event, tree, _ in
            guard case .press("Greet", _) = event else { return }
            let name = tree.elements.first { $0.handle == 1 }?.value ?? ""
            if let index = tree.elements.firstIndex(where: { $0.handle == 3 }) { tree.elements[index].value = "Hello, \(name)" }
        }
        let report = try await run(host, ["actions": steps([
            ["type": .string("Paris")],
            ["type": .string("Ada"), "into": .string("Name")],
            ["click": .string("Greet")],
        ])])
        let events = await host.events
        XCTAssertEqual(events, [.focus("City"), .setValue("Paris", into: "City"),
                                .focus("Name"), .setValue("Ada", into: "Name"), .press("Greet", action: "AXPress")])
        XCTAssertTrue(report.succeeded, report.text(fast))
        let result = try json(report)
        XCTAssertEqual(result["text_fields"] as? [String: String], ["Name": "", "City": ""])
        let after = try XCTUnwrap(result["after_actions"] as? [[String: Any]])
        XCTAssertEqual(after[0]["value"] as? String, "Paris")
        XCTAssertEqual(after[0]["note"] as? String, "typed into \"City\"")
        XCTAssertEqual(after[0]["text_fields"] as? [String: String], ["City": "Paris"])
        XCTAssertEqual(after[1]["value"] as? String, "Ada")
        XCTAssertEqual(after[1]["text_fields"] as? [String: String], ["Name": "Ada"])
        XCTAssertEqual(after[2]["static_texts"] as? [String], ["Hello, Ada"])

        // Without a focused field the first one is used; one that refuses text is reported.
        let first = FakeProgram(Self.window([Self.field("Amount", handle: 1), Self.field("Rate", handle: 2)]))
        _ = try await run(first, ["actions": steps([["type": .int(42)]])])
        let firstEvents = await first.events
        XCTAssertEqual(firstEvents, [.focus("Amount"), .setValue("42", into: "Amount")])
        let locked = try await run(FakeProgram(Self.window([Self.field("Code", handle: 1, settable: false)])),
                                   ["actions": steps([["type": .string("x")]])])
        XCTAssertEqual(try firstError(locked), "the text field \"Code\" does not accept text through Accessibility")
        let none = try await run(FakeProgram(Self.adder), ["actions": steps([["type": .string("x")]])])
        XCTAssertEqual(try firstError(none), "the window has no text field; labels are: 7, 3, Plus, equals-button")
    }

    func testKeysArePostedToTheProgramAndAKeyThatChangesNothingSaysWhy() async throws {
        let host = FakeProgram(Self.adder) { event, tree, _ in
            guard case .key(.character("7")) = event, let display = tree.elements.firstIndex(where: { $0.handle == 1 }) else { return }
            tree.elements[display].value = "7"
        }
        let report = try await run(host, ["actions": steps([
            ["key": .string("7")], ["key": .string("return")], ["key": .string("+")], ["key": .string("Escape")],
            ["key": .string("backspace")], ["key": .string("tab")], ["key": .string("space")],
        ])])
        let events = await host.events
        XCTAssertEqual(events, [.key(.character("7")), .key(.return), .key(.character("+")), .key(.escape),
                                .key(.delete), .key(.tab), .key(.space)])
        XCTAssertTrue(report.succeeded, report.text(fast))
        let after = try XCTUnwrap(try json(report)["after_actions"] as? [[String: Any]])
        XCTAssertEqual(after[0]["static_texts"] as? [String], ["7"])
        XCTAssertNil(after[0]["note"])
        XCTAssertEqual(after[1]["no_change"] as? Bool, true)
        XCTAssertEqual(after[1]["note"] as? String, AppVerificationPolicy.keyWithoutChange)

        for refused in ["cmd+c", "F5", "", "ab"] {
            guard case .failure(let invalid) = AppVerifyRequest.parse(
                ["target": .string("Adder"), "actions": steps([["key": .string(refused)]])], configuration: fast) else {
                return XCTFail("\(refused) is not a key verify_app sends")
            }
            XCTAssertTrue(invalid.message.hasPrefix("Error: step 1: key is one of return, escape, delete, tab, space"), invalid.message)
        }
        XCTAssertEqual(AppVerifyKey.return.characters, "\r")
        XCTAssertEqual(AppVerifyKey.delete.fixedKeyCode, UInt16(kVK_Delete))
        XCTAssertNil(AppVerifyKey.character("+").fixedKeyCode, "a character's key depends on the layout")
    }

    func testCharacterKeysFollowTheKeyboardLayout() {
        XCTAssertEqual(AppVerifyKey.usStroke(for: "7"), .init(keyCode: UInt16(kVK_ANSI_7), shift: false))
        XCTAssertEqual(AppVerifyKey.usStroke(for: "+"), .init(keyCode: UInt16(kVK_ANSI_Equal), shift: true))
        XCTAssertEqual(AppVerifyKey.usStroke(for: "*"), .init(keyCode: UInt16(kVK_ANSI_8), shift: true))
        XCTAssertEqual(AppVerifyKey.usStroke(for: "A"), .init(keyCode: UInt16(kVK_ANSI_A), shift: true))
        XCTAssertNil(AppVerifyKey.usStroke(for: "ж"))
        // A layout where the US slash key types a period and Shift-backslash a
        // slash (Russian): "/" must not be sent as the key that types ".".
        let russian: (UInt16, Bool) -> String? = { code, shift in
            switch (Int(code), shift) {
            case (kVK_ANSI_Slash, false): "."
            case (kVK_ANSI_Backslash, false): "\\"
            case (kVK_ANSI_Backslash, true): "/"
            case (kVK_ANSI_Semicolon, false): "ж"
            case (kVK_ANSI_7, false): "7"
            default: nil
            }
        }
        XCTAssertEqual(AppVerifyKey.stroke(for: "/", translate: russian), .init(keyCode: UInt16(kVK_ANSI_Backslash), shift: true))
        XCTAssertEqual(AppVerifyKey.stroke(for: "7", translate: russian), .init(keyCode: UInt16(kVK_ANSI_7), shift: false))
        XCTAssertEqual(AppVerifyKey.stroke(for: "ж", translate: russian), .init(keyCode: UInt16(kVK_ANSI_Semicolon), shift: false))
        XCTAssertNil(AppVerifyKey.stroke(for: "€", translate: russian))
    }

    // MARK: Crashes, no window, no elements

    func testACrashAfterAStepReportsTheExitAndTheProgramsOutput() async throws {
        let host = FakeProgram(Self.adder, output: "Fatal error: Index out of range") { event, _, state in
            if case .press("equals-button", _) = event { state = .exited(status: SIGTRAP, signal: true) }
        }
        let report = try await run(host, ["actions": steps([
            ["click": .string("7")], ["click": .string("equals-button")], ["click": .string("3")],
        ])])
        XCTAssertFalse(report.succeeded)
        let result = try json(report)
        XCTAssertEqual(result["crashed"] as? Bool, true)
        XCTAssertEqual(result["exit"] as? String, "signal 5 (SIGTRAP) after step 2 (click “equals-button”)")
        XCTAssertEqual(result["output"] as? String, "Fatal error: Index out of range")
        let after = try XCTUnwrap(result["after_actions"] as? [[String: Any]])
        XCTAssertEqual(after.count, 2, "nothing runs after the crash")
        XCTAssertEqual(after[1]["crashed"] as? Bool, true)
        XCTAssertEqual(result["errors"] as? [String], ["The program crashed after step 2 (click “equals-button”)."])
        let outcome = report.outcome(fast)
        XCTAssertEqual(outcome.kind, .failed)
        XCTAssertEqual(outcome.error, .providerFailure("The program crashed"))
        XCTAssertTrue(outcome.processMayHaveStarted)
    }

    func testAProgramThatEndsBeforeItsWindowOrShowsNoneIsReportedAndStopped() async throws {
        let crash = FakeProgram(Self.adder, exitBeforeWindow: .exited(status: 3, signal: false), output: "missing resource")
        let crashed = try await run(crash, ["actions": steps([["click": .string("7")]])])
        var result = try json(crashed)
        XCTAssertEqual(result["launched"] as? Bool, true)
        XCTAssertTrue(result["window"] is NSNull)
        XCTAssertEqual(result["crashed"] as? Bool, true)
        XCTAssertEqual(result["exit"] as? String, "status 3 before showing a window")
        XCTAssertEqual(result["output"] as? String, "missing resource")
        XCTAssertNil(result["after_actions"])
        let crashEvents = await crash.events
        XCTAssertEqual(crashEvents, [])

        let bundle = FakeProgram(Self.adder, exitBeforeWindow: .exitedWithoutStatus)
        result = try json(try await run(bundle, [:]))
        XCTAssertEqual(result["crashed"] as? Bool, true)
        XCTAssertTrue((result["exit"] as? String)?.contains("Launch Services reports no exit status") == true)

        let quiet = FakeProgram(Self.adder, windowAfterChecks: nil)
        let started = ContinuousClock.now
        let report = try await run(quiet, ["actions": steps([["click": .string("7")]])])
        XCTAssertLessThan(ContinuousClock.now - started, .seconds(5))
        result = try json(report)
        XCTAssertTrue(result["window"] is NSNull)
        XCTAssertEqual(result["crashed"] as? Bool, false)
        XCTAssertEqual(result["errors"] as? [String], ["No window appeared within 0.2 s, so the program was stopped. A menu-bar-only or command-line program has no window to show."])
        XCTAssertEqual(report.outcome(fast).error, .providerFailure("The program did not show a window"))
        let quietStops = await quiet.stops
        XCTAssertEqual(quietStops, 1)
        let quietEvents = await quiet.events
        XCTAssertEqual(quietEvents, [])
    }

    func testAWindowWithoutAccessibilityElementsSaysSoAndPointsToLaunchApp() async throws {
        let host = FakeProgram(Self.window([], title: "Canvas"))
        let report = try await run(host, ["actions": steps([["click": .string("Start")]])])
        let result = try json(report)
        XCTAssertEqual(result["window"] as? String, "Canvas")
        XCTAssertEqual(result["elements"] as? [String], [])
        XCTAssertEqual(result["errors"] as? [String], [AppVerificationPolicy.noElements])
        XCTAssertTrue(AppVerificationPolicy.noElements.contains("launch_app shows a picture of the window"))
        XCTAssertNil(result["after_actions"], "no step runs against a window it cannot read")
        let events = await host.events
        XCTAssertEqual(events, [])
        let readings = await host.readings
        XCTAssertGreaterThan(readings, 1, "the window is read again for a moment before it is called empty")
        XCTAssertFalse(report.text(fast).contains("Screenshot"))

        // Elements that appear a moment after the window are waited for.
        let late = FakeProgram(Self.adder, emptyReadings: 2, react: Self.adderLogic)
        let lateReport = try await run(late, ["actions": steps([["click": .string("7")]])])
        XCTAssertTrue(lateReport.succeeded, lateReport.text(fast))
    }

    func testWithoutAccessibilityNothingStarts() async throws {
        let host = FakeProgram(Self.adder, allowed: false)
        let report = try await run(host, ["actions": steps([["click": .string("7")]])])
        let launched = await host.launched
        XCTAssertEqual(launched, [])
        XCTAssertEqual(try json(report)["launched"] as? Bool, false)
        XCTAssertEqual(report.errors, [AppVerificationPolicy.accessibilityRequired])
        XCTAssertFalse(report.outcome(fast).processMayHaveStarted)
    }

    func testAFailedStartAndAProgramThatCannotBeStoppedAreReported() async throws {
        let failed = try await run(FakeProgram(Self.adder, launchFailure: "No such file"), [:])
        XCTAssertEqual(failed.errors, ["Could not start .build/out/Products/Debug/Adder: No such file"])
        XCTAssertEqual(failed.outcome(fast).error, .providerFailure("The program was not started"))

        let stuck = try await run(FakeProgram(Self.adder, stopSucceeds: false), [:])
        let outcome = stuck.outcome(fast)
        XCTAssertEqual(outcome.kind, .unknown)
        XCTAssertTrue(outcome.payload.hasPrefix("OUTCOME_UNKNOWN: the program could not be stopped"), outcome.payload)
    }

    func testCancellationStopsTheProgram() async throws {
        let host = FakeProgram(Self.adder, cancelOnPress: true)
        var configuration = fast
        configuration.stepSettleSeconds = 30
        let request = try AppVerifyRequest.parse(["target": .string("Adder"),
            "actions": steps([["click": .string("7")], ["click": .string("3")]])], configuration: configuration).get()
        let target = target
        // The press cancels the task running the check, as Stop would.
        let check = Task {
            try await AppVerifier(host: host, configuration: configuration)
                .run(request, target: target, workspaceRoot: URL(fileURLWithPath: "/nonexistent"), owner: nil)
        }
        let started = ContinuousClock.now
        switch await check.result {
        case .success: XCTFail("a cancelled check throws")
        case .failure(let error): XCTAssertTrue(error is CancellationError, "\(error)")
        }
        XCTAssertLessThan(ContinuousClock.now - started, .seconds(10), "the settle after the press is not waited out")
        let stops = await host.stops
        XCTAssertEqual(stops, 1)
        let events = await host.events
        XCTAssertEqual(events, [.press("7", action: "AXPress")])
    }

    func testTheTimeLimitEndsTheSteps() async throws {
        var configuration = fast
        configuration.totalSeconds = 0
        let host = FakeProgram(Self.adder)
        let report = try await run(host, ["actions": steps([["click": .string("7")], ["click": .string("3")]])], configuration: configuration)
        XCTAssertEqual(report.errors, ["The check reached its limit of 0 s before step 1; 2 steps were not run."])
        let events = await host.events
        XCTAssertEqual(events, [])
    }

    // MARK: A program that hangs or ends late (review of step 5)

    func testAProgramThatStopsAnsweringAfterTheLastStepDoesNotPass() async throws {
        let host = FakeProgram(Self.adder) { event, tree, process in
            AppVerificationTests.adderLogic(event, &tree, &process)
            if case .press("equals-button", _) = event { tree.unanswered = true }
        }
        let report = try await run(host, ["actions": steps([["click": .string("7")], ["click": .string("equals-button")]])])
        XCTAssertFalse(report.succeeded, report.text(fast))
        XCTAssertEqual(report.errors, [AppVerificationPolicy.notAnswering(after: 2)])
        let after = try XCTUnwrap(try json(report)["after_actions"] as? [[String: Any]])
        XCTAssertEqual(after.last?["not_answering"] as? Bool, true)
        XCTAssertNil(after.last?["elements_removed"], "an unanswered reading is not a window that emptied")
        let outcome = report.outcome(fast)
        XCTAssertEqual(outcome.kind, .failed)
        var state = try windowProgramState()
        state.advanceWorkspaceRevision()
        AppLaunchObservationPolicy.record(.init(callID: UUID(), toolName: AppVerificationPolicy.toolName, content: outcome.payload,
            error: outcome.error, startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false, outcomeKind: outcome.kind,
            providerWasInvoked: true, processMayHaveStarted: true), on: &state)
        XCTAssertNil(state.appWindowObservationReceiptsStorage, "a hung program leaves no window receipt")
    }

    func testAProgramThatHangsAsItsWindowOpensIsNotAWindowWithoutElements() async throws {
        var hung = Self.adder
        hung.unanswered = true
        let report = try await run(FakeProgram(hung), ["actions": steps([["click": .string("7")]])])
        XCTAssertEqual(report.errors, [AppVerificationPolicy.notAnswering(after: nil)])
        XCTAssertFalse(report.text(fast).contains("Metal"), "not the diagnosis for a window drawn without controls")
        XCTAssertFalse(report.succeeded)
    }

    func testAProgramThatEndsAfterTheLastReadingIsACrash() async throws {
        // How many state checks a passing check makes: the last is the one after the loop.
        let passing = FakeProgram(Self.adder, react: Self.adderLogic)
        let first = try await run(passing, ["actions": steps([["click": .string("7")]])])
        XCTAssertTrue(first.succeeded, first.text(fast))
        let checks = await passing.stateChecks
        let late = FakeProgram(Self.adder, output: "Fatal error: Unexpectedly found nil",
                               exitAtStateCheck: (checks, .exited(status: SIGTRAP, signal: true)), react: Self.adderLogic)
        let report = try await run(late, ["actions": steps([["click": .string("7")]])])
        XCTAssertFalse(report.succeeded)
        XCTAssertTrue(report.crashed)
        XCTAssertEqual(report.exit, "signal 5 (SIGTRAP) after step 1, the last one")
        XCTAssertEqual(report.output, "Fatal error: Unexpectedly found nil")
        XCTAssertEqual(report.outcome(fast).error, .providerFailure("The program crashed"))
    }

    func testAProgramThatEndsBetweenStepsIsACrashNotAMissingLabel() async throws {
        // Pressing 7 takes the window away; the program is found ended when step 2 finds nothing.
        let probe = FakeProgram(Self.adder) { event, tree, _ in
            if case .press("7", _) = event { tree.elements = [] }
        }
        _ = try await run(probe, ["actions": steps([["click": .string("7")]])])
        let checksBeforeStep2 = await probe.stateChecks - 1   // the last one was the check after the loop
        let host = FakeProgram(Self.adder, output: "Fatal error: Index out of range",
                               exitAtStateCheck: (checksBeforeStep2 + 1, .exited(status: SIGTRAP, signal: true))) { event, tree, _ in
            if case .press("7", _) = event { tree.elements = [] }
        }
        let report = try await run(host, ["actions": steps([["click": .string("7")], ["click": .string("3")]])])
        XCTAssertTrue(report.crashed, report.text(fast))
        XCTAssertEqual(report.errors, ["The program crashed after step 1."])
        XCTAssertFalse(report.text(fast).contains("no element labelled"), report.text(fast))
        XCTAssertEqual(report.output, "Fatal error: Index out of range")
    }

    @MainActor
    func testAnOlderBuildOfTheSameProductIsNotCheckedAsCurrent() async throws {
        let old = ".build/out/Products/Debug/Adder"
        let newer = ".llmini-build/SwiftPM/cache/out/Products/Debug/Adder"
        try write(old, "fixture", executable: true)
        try write(newer, "fixture", executable: true)
        try FileManager.default.setAttributes([.modificationDate: Date(timeIntervalSinceNow: -600)],
                                              ofItemAtPath: workspace.appendingPathComponent(old).path)
        let host = FakeProgram(Self.adder)
        let asked = Asked()
        let stale = try await provider(host, asked: asked).execute(
            .init(name: AppVerificationPolicy.toolName, arguments: ["target": .string(".build/debug/Adder")]),
            context: .init(taskID: UUID()))
        XCTAssertEqual(stale.kind, .failed)
        XCTAssertEqual(stale.payload, AppVerificationPolicy.staleTarget(old, newer: newer))
        XCTAssertFalse(stale.processMayHaveStarted)
        XCTAssertEqual(asked.titles, [], "an old build is not offered for a check")
        let launched = await host.launched
        XCTAssertEqual(launched, [])
        // The newest build is checked as usual.
        let current = try await provider(host, asked: asked).execute(
            .init(name: AppVerificationPolicy.toolName, arguments: ["target": .string(newer)]),
            context: .init(taskID: UUID()))
        XCTAssertEqual(current.kind, .succeeded, current.payload)
        let launchedNow = await host.launched
        XCTAssertEqual(launchedNow, [newer])
    }

    // MARK: The exam and the benchmark (review of step 5)

    func testTheExamAndTheBenchmarkAcceptAPassingVerifyApp() throws {
        func result(_ tool: String, _ kind: AgentRuntime.ToolOutcomeKind) -> AgentRuntime.ToolResult {
            .init(callID: UUID(), toolName: tool, content: "{}", error: kind == .succeeded ? nil : .providerFailure("x"),
                  startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false, outcomeKind: kind,
                  providerWasInvoked: true, processMayHaveStarted: true)
        }
        XCTAssertTrue(AppLaunchObservationPolicy.isPassingWindowCheck(result(AppVerificationPolicy.toolName, .succeeded)))
        XCTAssertTrue(AppLaunchObservationPolicy.isPassingWindowCheck(result(AppLaunchObservationPolicy.toolName, .succeeded)))
        XCTAssertFalse(AppLaunchObservationPolicy.isPassingWindowCheck(result(AppVerificationPolicy.toolName, .failed)))
        XCTAssertFalse(AppLaunchObservationPolicy.isPassingWindowCheck(result("terminal", .succeeded)))

        var verified = AgentRuntime.AgentState(task: "Counter")
        verified.toolHistory = [result(AppVerificationPolicy.toolName, .succeeded)]
        XCTAssertTrue(CodingBenchTask.windowWasChecked([verified]), "the exam accepts a passing verify_app")
        var failed = AgentRuntime.AgentState(task: "Counter")
        failed.toolHistory = [result(AppVerificationPolicy.toolName, .failed), result(AppLaunchObservationPolicy.toolName, .failed)]
        XCTAssertFalse(CodingBenchTask.windowWasChecked([failed]))
        var observed = try windowProgramState()
        observed.advanceWorkspaceRevision()
        AppLaunchObservationPolicy.record(result(AppVerificationPolicy.toolName, .succeeded), on: &observed)
        observed.toolHistory = []
        XCTAssertTrue(CodingBenchTask.windowWasChecked([observed]), "a window receipt at the current revision is a check")
    }

    // MARK: Bounds

    func testTheResultStaysWithinItsBounds() async throws {
        let configuration = fast
        let long = String(repeating: "Long label ", count: 40)
        var elements = (1...400).map { Self.button("\(long)\($0)", handle: $0) }
        elements += (1...200).map { Self.text("Row \($0) " + long, handle: 1_000 + $0) }
        elements.append(Self.button("Next", handle: 5_000))
        let host = FakeProgram(Self.window(elements, title: long)) { event, tree, _ in
            guard case .press("Next", _) = event else { return }
            for index in tree.elements.indices where tree.elements[index].role == "AXStaticText" {
                tree.elements[index].value = (tree.elements[index].value ?? "") + "+"
            }
        }
        let count = configuration.maximumSteps
        let report = try await run(host, ["actions": .array(Array(repeating: .object(["click": .string("Next")]), count: count))])
        XCTAssertTrue(report.succeeded)
        let text = report.text(configuration)
        XCTAssertLessThanOrEqual(text.utf8.count, configuration.maximumResultBytes, text)
        let result = try json(report)
        let labels = try XCTUnwrap(result["elements"] as? [String])
        XCTAssertLessThanOrEqual(labels.count, configuration.maximumLabels + 1)
        XCTAssertTrue(labels.last?.hasPrefix("… ") == true && labels.last?.hasSuffix(" more") == true, "\(labels.last ?? "")")
        XCTAssertTrue(labels.dropLast().allSatisfy { $0.utf8.count <= configuration.maximumTextBytes })
        XCTAssertTrue(labels[0].hasSuffix("…"))
        let after = try XCTUnwrap(result["after_actions"] as? [[String: Any]])
        XCTAssertLessThan(after.count, count, "steps that do not fit are named, not shown")
        XCTAssertTrue(after.contains { ($0["omitted"] as? String)?.contains("the result is limited in size") == true })
        XCTAssertNotNil(after.last?["static_texts_added"], "the last step is always shown")

        guard case .failure(let tooMany) = AppVerifyRequest.parse(
            ["target": .string("Adder"), "actions": .array(Array(repeating: .object(["click": .string("Next")]), count: count + 1))],
            configuration: configuration) else { return XCTFail("more steps than one call holds") }
        XCTAssertEqual(tooMany.message, "Error: at most \(count) steps fit in one call; split them over several calls.")
        guard case .failure(let tooLong) = AppVerifyRequest.parse(
            ["target": .string("Adder"), "actions": steps([["type": .string(String(repeating: "x", count: configuration.maximumTypedBytes + 1))]])],
            configuration: configuration) else { return XCTFail("more text than one step types") }
        XCTAssertTrue(tooLong.message.contains("at most \(configuration.maximumTypedBytes) bytes"), tooLong.message)
    }

    func testALongReadingShowsOnlyTheTextsThatCameAndWent() async throws {
        let rows = (1...12).map { Self.text("Row \($0)", handle: $0) }
        let host = FakeProgram(Self.window(rows + [Self.button("Add", handle: 50)])) { event, tree, _ in
            if case .press("Add", _) = event { tree.elements.append(AppVerificationTests.text("Row 13", handle: 13)) }
        }
        let report = try await run(host, ["actions": steps([["click": .string("Add")]]), "read": .string("static_texts")])
        let after = try XCTUnwrap(try json(report)["after_actions"] as? [[String: Any]])
        XCTAssertEqual(after.first?["static_texts_added"] as? [String], ["Row 13"])
        XCTAssertNil(after.first?["static_texts"])
    }

    // MARK: The request

    func testStepsArriveInTheShapesModelsSend() throws {
        let configuration = fast
        func parsed(_ arguments: [String: JSONValue]) throws -> AppVerifyRequest {
            try AppVerifyRequest.parse(arguments, configuration: configuration).get()
        }
        let text = try parsed(["path": .string("Adder.app"), "actions": .string(#"[{"click": "7"}, {"key": "return"}]"#)])
        XCTAssertEqual(text.target, "Adder.app")
        XCTAssertEqual(text.steps, [.click("7", index: nil), .key(.return)])
        let single = try parsed(["target": .string("Adder"), "actions": .object(["type": .string("hi"), "into": .string("Name")])])
        XCTAssertEqual(single.steps, [.type("hi", into: "Name", index: nil)])
        let verbose = try parsed(["target": .string("Adder"), "actions": steps([
            ["action": .string("click"), "label": .string("OK")],
            ["action": .string("type"), "text": .string("Ada"), "label": .string("Name")],
            ["action": .string("press_key"), "key": .string("escape")],
        ])])
        XCTAssertEqual(verbose.steps, [.click("OK", index: nil), .type("Ada", into: "Name", index: nil), .key(.escape)])
        let bare = try parsed(["target": .string("Adder"), "actions": .array([.string("OK"), .object(["click": .string("Row"), "index": .int(2)])])])
        XCTAssertEqual(bare.steps, [.click("OK", index: nil), .click("Row", index: 2)])
        XCTAssertEqual(try parsed(["target": .string("Adder")]).read, Set(AppVerifyRequest.ReadPart.allCases))
        let read = try parsed(["target": .string("Adder"), "read": .array([.string("static_texts"), .string("pixels")])])
        XCTAssertEqual(read.read, [.staticTexts])
        XCTAssertEqual(read.notes, ["read: ignored \"pixels\"; the names are title, buttons, static_texts, text_fields"])

        for bad: [String: JSONValue] in [
            [:],
            ["target": .string("Adder"), "actions": .string("click 7")],
            ["target": .string("Adder"), "actions": steps([["click": .string("7"), "key": .string("return")]])],
            ["target": .string("Adder"), "actions": steps([["drag": .string("7")]])],
            ["target": .string("Adder"), "actions": steps([["click": .string("7"), "times": .int(2)]])],
        ] {
            guard case .failure(let invalid) = AppVerifyRequest.parse(bad, configuration: configuration) else {
                return XCTFail("\(bad) is not a request")
            }
            XCTAssertTrue(invalid.message.hasPrefix("Error: "), invalid.message)
        }
    }

    // MARK: The tool in the catalog

    private var workspace: URL!

    override func setUpWithError() throws {
        workspace = TestFixtureDirectory.root.appendingPathComponent("LLMini-Verify-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: workspace)
    }

    private func write(_ relativePath: String, _ contents: String, executable: Bool = false) throws {
        let url = workspace.appendingPathComponent(relativePath)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try contents.write(to: url, atomically: true, encoding: .utf8)
        if executable { try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path) }
    }

    @MainActor private final class Asked {
        var titles: [String] = []
        var details: [String] = []
        var events: [(String, String)] = []
    }

    @MainActor
    private func provider(_ host: FakeProgram, approve: Bool = true, asked: Asked,
                          commandsAllowed: Bool = true) -> AppLaunchToolProvider {
        var provider = AppLaunchToolProvider(policy: WorkspacePathPolicy(rootURL: workspace), requestApproval: { title, detail in
            asked.titles.append(title)
            asked.details.append(detail)
            return approve
        }, onEvent: { name, summary, _, _ in asked.events.append((name, summary)) },
        commandsAllowed: { commandsAllowed })
        provider.verifyAppConfiguration = fast
        provider.makeVerificationHost = { _ in host }
        return provider
    }

    @MainActor
    func testTheTargetIsResolvedExactlyAsLaunchAppResolvesIt() async throws {
        #if arch(arm64)
        let triple = "arm64-apple-macosx"
        #else
        let triple = "x86_64-apple-macosx"
        #endif
        try write(".build/out/Products/Debug/Adder", "fixture", executable: true)
        try write("Native/.build/\(triple)/debug/Native", "fixture", executable: true)
        try write("Build/Adder.app/Contents/Info.plist", """
            <?xml version="1.0" encoding="UTF-8"?>
            <plist version="1.0"><dict><key>CFBundleExecutable</key><string>AdderBin</string></dict></plist>
            """)
        try write("Build/Adder.app/Contents/MacOS/AdderBin", "fixture", executable: true)
        let host = FakeProgram(Self.adder)
        let asked = Asked()
        let tool = provider(host, asked: asked)
        for (argument, path) in [("target", "./.build/debug/Adder"), ("path", "Native/.build/debug/Native"),
                                 ("target", "Build/Adder.app/")] {
            let outcome = try await tool.execute(.init(name: AppVerificationPolicy.toolName, arguments: [argument: .string(path)]),
                                                 context: .init(taskID: UUID()))
            XCTAssertEqual(outcome.kind, .succeeded, outcome.payload)
        }
        let launched = await host.launched
        XCTAssertEqual(launched, [".build/out/Products/Debug/Adder", "Native/.build/\(triple)/debug/Native",
                                  "Build/Adder.app/Contents/MacOS/AdderBin"])
        XCTAssertEqual(asked.titles.count, 3, "every check that starts a program asks first")
        XCTAssertEqual(asked.events.map { $0.0 }, Array(repeating: AppVerificationPolicy.toolName, count: 3))

        for missing in [".build/debug/Other", "../outside/run", "/Applications/Calculator.app"] {
            let outcome = try await tool.execute(.init(name: AppVerificationPolicy.toolName, arguments: ["target": .string(missing)]),
                                                 context: .init(taskID: UUID()))
            XCTAssertEqual(outcome.kind, .failed, missing)
            XCTAssertFalse(outcome.processMayHaveStarted)
        }
        let recovery = try await tool.execute(.init(name: AppVerificationPolicy.toolName, arguments: ["target": .string(".build/debug/Other")]),
                                              context: .init(taskID: UUID()))
        XCTAssertTrue(recovery.payload.contains("Built executables: .build/out/Products/Debug/Adder"), recovery.payload)
        XCTAssertEqual(asked.titles.count, 3, "a path that names no program asks nothing")
        let after = await host.launched
        XCTAssertEqual(after.count, 3)
    }

    @MainActor
    func testTheApprovalListsTheStepsAndADeclinedCheckStartsNothing() async throws {
        try write(".build/out/Products/Debug/Adder", "fixture", executable: true)
        let host = FakeProgram(Self.adder)
        let asked = Asked()
        let outcome = try await provider(host, approve: false, asked: asked).execute(
            .init(name: AppVerificationPolicy.toolName, arguments: [
                "target": .string(".build/debug/Adder"),
                "actions": steps([["click": .string("7")], ["type": .string("a\nb"), "into": .string("Name")], ["key": .string("return")]]),
            ]), context: .init(taskID: UUID()))
        XCTAssertEqual(outcome.kind, .declined)
        let launched = await host.launched
        XCTAssertEqual(launched, [])
        XCTAssertEqual(asked.titles, [AppVerificationPolicy.approvalTitle("Adder")])
        let detail = try XCTUnwrap(asked.details.first)
        XCTAssertTrue(detail.contains("Program: .build/out/Products/Debug/Adder"), detail)
        XCTAssertTrue(detail.hasSuffix(AppVerificationPolicy.approvalExplanation(seconds: 1, hasSteps: true)
            + "\n• click “7”\n• type “a\\nb” into “Name”\n• key return"), detail)

        let blocked = FakeProgram(Self.adder)
        let refused = try await provider(blocked, asked: Asked(), commandsAllowed: false).execute(
            .init(name: AppVerificationPolicy.toolName, arguments: ["target": .string(".build/debug/Adder")]),
            context: .init(taskID: UUID()))
        XCTAssertEqual(refused.kind, .declined)
        let blockedLaunches = await blocked.launched
        XCTAssertEqual(blockedLaunches, [])

        let closed = FakeProgram(Self.adder, allowed: false)
        let closedAsked = Asked()
        let denied = try await provider(closed, asked: closedAsked).execute(
            .init(name: AppVerificationPolicy.toolName, arguments: ["target": .string(".build/debug/Adder")]),
            context: .init(taskID: UUID()))
        XCTAssertEqual(denied.kind, .failed)
        XCTAssertEqual(denied.payload, AppVerificationPolicy.accessibilityRequired)
        XCTAssertEqual(closedAsked.titles, [], "a check that cannot press anything does not ask the user")
    }

    func testVerifyAppIsOfferedWithLaunchAppUnderTheSameConditions() throws {
        let names = AppLaunchToolProvider.definitions.map(\.name)
        XCTAssertEqual(names, [AppLaunchObservationPolicy.toolName, AppVerificationPolicy.toolName])
        XCTAssertTrue(AppLaunchToolProvider.definitions.allSatisfy { $0.permission == .processExecution })
        let specs = AppLaunchToolProvider.toolSpecs.compactMap { ($0["function"] as? [String: any Sendable]) }
        XCTAssertEqual(specs.compactMap { $0["name"] as? String }, names)
        let verify = try XCTUnwrap(specs.last)
        let parameters = try XCTUnwrap(verify["parameters"] as? [String: any Sendable])
        XCTAssertEqual(parameters["required"] as? [String], ["target"])
        XCTAssertEqual(Set((parameters["properties"] as? [String: any Sendable])?.keys.map { $0 } ?? []), ["target", "actions", "read"])
        // The model's text names no task and no particular program.
        let description = AppVerificationPolicy.toolDescription.lowercased()
        for word in ["calculator", "minesweeper", "converter", "game", "×", "÷"] {
            XCTAssertFalse(description.contains(word), word)
        }
        XCTAssertTrue(AppLaunchToolProvider.toolDescription.hasSuffix("To press buttons, type or send keys in the window, use verify_app."))
        XCTAssertFalse(TerminalToolbox.toolDescription.contains("verify_app"), "runs without the app tools get the terminal text too")

        // One provider: whenever launch_app is offered or frozen, so is verify_app.
        let frozen = try AgentRuntime.ToolCapabilityManifest(
            registeredDefinitions: AppLaunchToolProvider.definitions, modelVisibleSchemaJSON: "[]",
            modelVisibleToolNames: names, permissionProfile: [.processExecution],
            modelRuntime: .init(format: .mlx, packageFormat: .mlxSafetensors, modelKind: .llm, toolCalling: .declared,
                                modelIdentifier: "/owned/model", packageFingerprint: String(repeating: "d", count: 64)),
            workspaceRoot: nil, computerTarget: nil, mcpServers: [])
        XCTAssertTrue(AppLaunchToolProvider.isAvailable(frozenManifest: frozen, isResuming: true))
        XCTAssertTrue(AppLaunchToolProvider.shouldOffer(agentMode: true, terminalAvailable: true, frozenManifest: nil, isResuming: false))
        XCTAssertFalse(AppLaunchToolProvider.shouldOffer(agentMode: true, terminalAvailable: false, frozenManifest: nil, isResuming: false))
        XCTAssertFalse(AppLaunchToolProvider.shouldOffer(agentMode: false, terminalAvailable: true, frozenManifest: nil, isResuming: false))
    }

    @MainActor
    func testTheRuntimeRoutesVerifyAppCallsInTheShapesModelsSend() async throws {
        try write(".build/out/Products/Debug/Adder", "fixture", executable: true)
        let host = FakeProgram(Self.adder, react: Self.adderLogic)
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider(host, asked: Asked())])
        let context = AgentRuntime.ToolExecutionContext(taskID: UUID(), permissionProfile: [.processExecution])
        let calls: [[String: JSONValue]] = [
            ["target": .string(".build/debug/Adder"), "actions": .string(#"[{"click": "7"}]"#)],
            ["path": .string(".build/debug/Adder"), "actions": .object(["click": .string("3")]), "read": .string("static_texts")],
            ["target": .string(".build/debug/Adder"), "actions": steps([["click": .string("7")]]), "read": .array([.string("buttons")])],
        ]
        for arguments in calls {
            let result = await runtime.execute(.init(name: AppVerificationPolicy.toolName, arguments: arguments), context: context, maximumAttempts: 1)
            XCTAssertTrue(result.succeeded, result.content)
            XCTAssertTrue(result.content.hasPrefix("{\"launched\": true"), result.content)
        }
        let unknown = await runtime.execute(.init(name: AppVerificationPolicy.toolName,
            arguments: ["target": .string(".build/debug/Adder"), "keep_running": .bool(true)]), context: context, maximumAttempts: 1)
        XCTAssertFalse(unknown.succeeded)
        let events = await host.events
        XCTAssertEqual(events, [.press("7", action: "AXPress"), .press("3", action: "AXPress"), .press("7", action: "AXPress")])
        let denied = await runtime.execute(.init(name: AppVerificationPolicy.toolName, arguments: ["target": .string(".build/debug/Adder")]),
                                           context: .init(taskID: UUID(), permissionProfile: [.readOnly]), maximumAttempts: 1)
        XCTAssertFalse(denied.succeeded, "verify_app runs project code: it needs the process permission")
    }

    // MARK: The window observation

    private func windowProgramState() throws -> AgentRuntime.AgentState {
        var state = AgentRuntime.AgentState(task: "Build the adder")
        let definitions = [AgentRuntime.ToolDefinition(name: "read_file", description: "Read", permission: .readOnly)]
            + AppLaunchToolProvider.definitions
        state.toolCapabilityManifestStorage = try .init(
            registeredDefinitions: definitions, modelVisibleSchemaJSON: "[]",
            modelVisibleToolNames: definitions.map(\.name), permissionProfile: [.readOnly, .processExecution],
            modelRuntime: .init(format: .mlx, packageFormat: .mlxSafetensors, modelKind: .llm, toolCalling: .declared),
            workspaceRoot: nil, computerTarget: nil, mcpServers: [], projectMemoryEnabled: false)
        state.guiApplicationWorkspaceStorage = true
        return state
    }

    /// A verify_app call through the runtime, as a run records it.
    @MainActor
    private func checked(_ host: FakeProgram, _ actions: [[String: JSONValue]] = []) async throws -> AgentRuntime.ToolResult {
        try write(".build/out/Products/Debug/Adder", "fixture", executable: true)
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider(host, asked: Asked())])
        return await runtime.execute(.init(name: AppVerificationPolicy.toolName,
                                           arguments: ["target": .string(".build/debug/Adder"), "actions": steps(actions)]),
                                     context: .init(taskID: UUID(), permissionProfile: [.processExecution]), maximumAttempts: 1)
    }

    @MainActor
    func testAPassingCheckAfterAChangeIsTheWindowObservation() async throws {
        var state = try windowProgramState()
        state.advanceWorkspaceRevision()
        XCTAssertTrue(AppLaunchObservationPolicy.requiresObservation(state))
        let result = try await checked(FakeProgram(Self.adder, react: Self.adderLogic), [["click": .string("7")]])
        XCTAssertTrue(result.succeeded, result.content)
        // Through the run's own recording, as for launch_app.
        let recorded = await AgentRuntime.StateStore(state: state).record(result)
        XCTAssertEqual(recorded.appWindowObservationReceiptsStorage?.last?.callID, result.callID)
        XCTAssertEqual(recorded.appWindowObservationReceiptsStorage?.last?.revision, state.workspaceRevision)
        XCTAssertFalse(AppLaunchObservationPolicy.requiresObservation(recorded), "a passing check is the window observation")
        XCTAssertEqual(AppLaunchObservationPolicy.completionWork(recorded), [])
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.assess(text: "Done", state: recorded, includeActionClaims: false)
            .remainingWork.contains(AppLaunchObservationPolicy.remainingWork))
        var changed = recorded
        changed.advanceWorkspaceRevision()
        XCTAssertTrue(AppLaunchObservationPolicy.requiresObservation(changed), "a later change needs a new look")
        // What the model reads about the window check names both tools.
        XCTAssertTrue(AppLaunchObservationPolicy.remainingWork.contains("verify_app"))
        XCTAssertTrue(AppLaunchObservationPolicy.promptGuidance.contains("verify_app"))
    }

    @MainActor
    func testACheckThatCannotSeeTheLayoutLeavesTheFindingsThatStand() async throws {
        var state = try windowProgramState()
        state.advanceWorkspaceRevision()
        let finding = "- Grid sibling controls touching with 0-pt gap: 16; e.g. (0,0, 80×60) / (80,0, 80×60)."
        AppLaunchObservationPolicy.record(AgentRuntime.ToolResult(
            callID: UUID(), toolName: AppLaunchObservationPolicy.toolName, content: "Window: 320×480", error: nil,
            startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false, outcomeKind: .succeeded,
            providerWasInvoked: true, processMayHaveStarted: true, appLayoutFindings: [finding]), on: &state)
        XCTAssertEqual(AppLaunchObservationPolicy.unresolvedLayoutFindings(state), [finding])

        // A change, then a passing check that could not read the geometry.
        state.advanceWorkspaceRevision()
        let blind = try await checked(FakeProgram(Self.adder, findings: nil))
        XCTAssertTrue(blind.succeeded, blind.content)
        XCTAssertNil(blind.appLayoutFindingsStorage)
        AppLaunchObservationPolicy.record(blind, on: &state)
        XCTAssertFalse(AppLaunchObservationPolicy.requiresObservation(state), "the window was seen after the change")
        XCTAssertEqual(AppLaunchObservationPolicy.unresolvedLayoutFindings(state), [finding], "a check that could not look clears nothing")
        XCTAssertEqual(AppLaunchObservationPolicy.completionWork(state).count, 1)
        XCTAssertTrue(AppLaunchObservationPolicy.completionWork(state).first?.contains(finding) == true)

        // A check that looked again and found the layout clean clears it.
        let clean = try await checked(FakeProgram(Self.adder, findings: []))
        XCTAssertEqual(clean.appLayoutFindingsStorage, [])
        AppLaunchObservationPolicy.record(clean, on: &state)
        XCTAssertEqual(AppLaunchObservationPolicy.unresolvedLayoutFindings(state), [])
        XCTAssertEqual(AppLaunchObservationPolicy.completionWork(state), [])

        // One that looked and found something records it and shows it to the model.
        let found = try await checked(FakeProgram(Self.adder, findings: [finding]))
        XCTAssertTrue(found.content.contains("\"layout_findings\": [\"Grid sibling controls touching with 0-pt gap: 16;"), found.content)
        AppLaunchObservationPolicy.record(found, on: &state)
        XCTAssertEqual(AppLaunchObservationPolicy.unresolvedLayoutFindings(state), [finding])
    }

    @MainActor
    func testACheckThatCrashedShowedNoWindowOrDidNotPassRecordsNothing() async throws {
        var state = try windowProgramState()
        state.advanceWorkspaceRevision()
        let crash = FakeProgram(Self.adder) { event, _, process in
            if case .press("7", _) = event { process = .exited(status: SIGSEGV, signal: true) }
        }
        let results = [
            try await checked(crash, [["click": .string("7")]]),
            try await checked(FakeProgram(Self.adder, windowAfterChecks: nil)),
            try await checked(FakeProgram(Self.adder, exitBeforeWindow: .exited(status: 1, signal: false))),
            try await checked(FakeProgram(Self.window([]))),
            try await checked(FakeProgram(Self.adder), [["click": .string("8")]]),
        ]
        for result in results {
            XCTAssertFalse(result.succeeded, result.content)
            AppLaunchObservationPolicy.record(result, on: &state)
        }
        XCTAssertNil(state.appWindowObservationReceiptsStorage, "a crash, no window, no elements or a failed step is no observation")
        XCTAssertTrue(AppLaunchObservationPolicy.requiresObservation(state))
    }

    // MARK: The configuration

    func testTheConfigurationHoldsEveryVerifyAppNumberAndAFileChangesOnlyWhatItNames() throws {
        let defaults = AgentHarnessConfiguration.default.verifyApp
        XCTAssertEqual(defaults.windowWaitSeconds, 10, "spec 6.7: wait for the window at most 10 s")
        XCTAssertEqual(AppVerificationPolicy.definition.timeoutSeconds, 120)
        XCTAssertLessThan(defaults.totalSeconds, AppVerificationPolicy.definition.timeoutSeconds,
                          "the check ends before the tool's own limit and still quits the program")
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("verify-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: file) }
        try Data(#"{"verifyApp":{"windowWaitSeconds":3,"maximumSteps":5}}"#.utf8).write(to: file)
        let loaded = AgentHarnessConfiguration.load(environment: [AgentHarnessConfiguration.environmentKey: file.path])
        XCTAssertEqual(loaded.source, "file")
        XCTAssertEqual(loaded.value.verifyApp.windowWaitSeconds, 3)
        XCTAssertEqual(loaded.value.verifyApp.maximumSteps, 5)
        var expected = defaults
        expected.windowWaitSeconds = 3
        expected.maximumSteps = 5
        XCTAssertEqual(loaded.value.verifyApp, expected)
        XCTAssertEqual(loaded.value.passLog, AgentHarnessConfiguration.default.passLog)
        XCTAssertEqual(loaded.value.projectState, AgentHarnessConfiguration.default.projectState)
    }

    // MARK: A real program (opt-in)

    /// Presses a button of a real windowed program through the real host. Off
    /// by default; set `LLMINI_REAL_APP_LAUNCH_PROBE` to a folder holding an
    /// executable named LaunchProbe that opens a window with a "New game"
    /// button (the probe launch_app's physical test uses). The test host needs
    /// Accessibility access for the press; without it the check says so.
    func testPhysicalVerifyAppPressesAButtonOfARealProgram() async throws {
        guard let folder = ProcessInfo.processInfo.environment["LLMINI_REAL_APP_LAUNCH_PROBE"], !folder.isEmpty else {
            throw XCTSkip("Physical launch probe is opt-in; set LLMINI_REAL_APP_LAUNCH_PROBE")
        }
        let root = URL(fileURLWithPath: folder, isDirectory: true)
        let configuration = AgentHarnessConfiguration.default.verifyApp
        let target = try AppLaunchTargetResolver.resolve("LaunchProbe", policy: WorkspacePathPolicy(rootURL: root))
        let request = try AppVerifyRequest.parse(["target": .string("LaunchProbe"),
                                                  "actions": steps([["click": .string("New game")]])],
                                                 configuration: configuration).get()
        let report = try await AppVerifier(host: SystemAppVerificationHost(configuration: configuration), configuration: configuration)
            .run(request, target: target, workspaceRoot: root, owner: nil)
        let text = report.text(configuration)
        if let output = ProcessInfo.processInfo.environment["LLMINI_REAL_APP_LAUNCH_REPORT"], !output.isEmpty {
            try text.write(toFile: output, atomically: true, encoding: .utf8)
        }
        guard SystemComputerPermissionClient.shared.status(for: .accessibility) == .allowed else {
            XCTAssertEqual(report.errors, [AppVerificationPolicy.accessibilityRequired], text)
            return
        }
        XCTAssertTrue(report.succeeded, text)
        XCTAssertTrue(report.initial?.labels.contains("New game") == true, text)
        XCTAssertTrue(report.stopped, text)
    }
}
