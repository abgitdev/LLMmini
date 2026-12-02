import AppKit
import Foundation
import Darwin

/// An independent harmless target. The acceptance caller cannot increment the
/// counters through files or IPC; only the real AppKit button actions do that.
@MainActor
final class FixtureDelegate: NSObject, NSApplicationDelegate, NSTextFieldDelegate {
    static let bundleID = "io.github.abgitdev.llmmini.computer-use-fixture"
    let directory: URL
    let nonce: String
    let receipt: URL
    let directoryDevice: dev_t
    let directoryInode: ino_t
    let initialCounter: Int
    let processStartSeconds: UInt64
    let processStartMicroseconds: UInt64
    var primary: NSWindow!
    var secondary: NSWindow?
    var primaryButton: NSButton!
    var field: NSTextField!
    var status: NSTextField!
    var counter = 0
    var secondaryCounter = 0
    var lastText = ""
    var events: [[String: Any]] = []
    var timer: Timer?
    var receiptFailed = false
    var inputMonitor: Any?
    var inputEvents: [[String: Any]] = []
    let calculatorMode: Bool
    var calculatorPanel: NSView?
    var calculatorDisplay = "0"
    var calculatorPresses: [String] = []

    init(arguments args: [String]) throws {
        guard (args.count == 5 || (args.count == 6 && args[5] == "--calculator")), args[1] == "--receipt-directory", args[3] == "--nonce",
              Bundle.main.bundleIdentifier == Self.bundleID,
              (1...64).contains(args[4].utf8.count),
              args[4].utf8.allSatisfy({ (48...57).contains($0) || (65...90).contains($0) || (97...122).contains($0) || $0 == 45 }) else {
            throw FixtureError("Use the dedicated fixture app with --receipt-directory <repo .local directory> --nonce <ASCII token>.")
        }
        calculatorMode = args.count == 6
        let requested = URL(fileURLWithPath: args[2], isDirectory: true).standardizedFileURL
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().resolvingSymlinksInPath()
        let allowed = repository.appendingPathComponent(".local", isDirectory: true).pathComponents
        var identity = stat()
        guard requested.path.hasPrefix("/"), requested == requested.resolvingSymlinksInPath(),
              requested.pathComponents.count > allowed.count,
              Array(requested.pathComponents.prefix(allowed.count)) == allowed,
              lstat(requested.path, &identity) == 0, (identity.st_mode & S_IFMT) == S_IFDIR else {
            throw FixtureError("Receipt directory must already exist under this repository's real .local directory.")
        }
        // Kernel birth identity is available before AppKit has populated the
        // optional NSRunningApplication.launchDate. This is independent evidence
        // for native quit/relaunch and PID-reuse checks in the controlling host.
        let pid = getpid()
        var processInfo = proc_bsdinfo()
        let processInfoSize = Int32(MemoryLayout<proc_bsdinfo>.size)
        let processInfoBytes = withUnsafeMutablePointer(to: &processInfo) {
            proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, $0, processInfoSize)
        }
        guard processInfoBytes == processInfoSize, processInfo.pbi_pid == UInt32(pid),
              processInfo.pbi_status != UInt32(SZOMB), processInfo.pbi_start_tvsec > 0,
              processInfo.pbi_start_tvusec < 1_000_000 else {
            throw FixtureError("The independent fixture kernel process birth identity is unavailable.")
        }
        processStartSeconds = processInfo.pbi_start_tvsec
        processStartMicroseconds = processInfo.pbi_start_tvusec
        directory = requested
        nonce = args[4]
        initialCounter = 1_000 + Int(args[4].utf8.reduce(UInt64(2_166_136_261)) { ($0 ^ UInt64($1)) &* 16_777_619 } % 8_000)
        counter = initialCounter
        receipt = requested.appendingPathComponent("fixture-\(args[4]).json")
        directoryDevice = identity.st_dev
        directoryInode = identity.st_ino
        guard !FileManager.default.fileExists(atPath: receipt.path) else { throw FixtureError("This nonce already owns a receipt; choose a fresh nonce.") }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let menu = NSMenu()
        let applicationItem = NSMenuItem()
        let applicationMenu = NSMenu(title: "Computer Use Fixture")
        let quitItem = NSMenuItem(title: "Quit Computer Use Fixture", action: #selector(quitFromMenu), keyEquivalent: "q")
        quitItem.keyEquivalentModifierMask = [.command]
        quitItem.target = self
        applicationMenu.addItem(quitItem)
        applicationItem.submenu = applicationMenu
        menu.addItem(applicationItem)
        NSApp.mainMenu = menu
        primary = makeWindow(title: "LLMmini Computer Use Fixture \(nonce)", origin: NSPoint(x: 80, y: 100))
        let content = primary.contentView!
        let heading = NSTextField(labelWithString: "Harmless Computer Use fixture — \(nonce)")
        heading.frame = NSRect(x: 24, y: 276, width: 530, height: 24)
        heading.setAccessibilityLabel("Fixture nonce \(nonce)")
        content.addSubview(heading)
        primaryButton = button("Increment primary counter", action: #selector(incrementPrimary), frame: NSRect(x: 24, y: 220, width: 230, height: 34))
        primaryButton.setAccessibilityIdentifier("fixture.primaryCounter")
        content.addSubview(primaryButton)
        field = NSTextField(string: "")
        field.frame = NSRect(x: 24, y: 164, width: 510, height: 30)
        field.placeholderString = "Harmless local text"
        field.setAccessibilityLabel("Fixture text value")
        field.delegate = self
        content.addSubview(field)
        status = NSTextField(labelWithString: "Primary counter: \(counter); secondary counter: 0")
        status.frame = NSRect(x: 24, y: 120, width: 510, height: 24)
        content.addSubview(status)
        content.addSubview(button("Create secondary window", action: #selector(createSecondary), frame: NSRect(x: 24, y: 70, width: 240, height: 32)))
        content.addSubview(button("Move primary control to secondary", action: #selector(reparentPrimary), frame: NSRect(x: 24, y: 24, width: 300, height: 32)))
        content.addSubview(button("Reset primary counter", action: #selector(resetPrimary), frame: NSRect(x: 330, y: 24, width: 220, height: 32)))
        if calculatorMode {
            primary.setContentSize(NSSize(width: 580, height: 500))
            let panel = NSView(frame: NSRect(x: 24, y: 330, width: 530, height: 150))
            content.addSubview(panel); calculatorPanel = panel
            rebuildCalculator()
        }
        primary.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        inputMonitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .leftMouseDown]) { [weak self] event in
            guard let self, self.inputEvents.count < 256 else { return event }
            // Fixture-only provenance, without typed characters. A field change
            // with no event can be distinguished from local/HID/posted input.
            self.inputEvents.append([
                "timestamp": Date().timeIntervalSince1970,
                "eventType": event.type.rawValue, "keyCode": event.keyCode,
                "windowNumber": event.windowNumber,
                "sourcePID": event.cgEvent?.getIntegerValueField(.eventSourceUnixProcessID) ?? -1,
                "sourceState": event.cgEvent?.getIntegerValueField(.eventSourceStateID) ?? -1,
                "fieldFocused": self.field.currentEditor() != nil
            ])
            return event
        }
        record("launched")
        timer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.observeText() }
        }
    }

    private func makeWindow(title: String, origin: NSPoint) -> NSWindow {
        let window = NSWindow(contentRect: NSRect(origin: origin, size: NSSize(width: 580, height: 320)),
                              styleMask: [.titled, .closable], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.title = title
        return window
    }

    private func button(_ title: String, action: Selector, frame: NSRect) -> NSButton {
        let button = NSButton(title: title, target: self, action: action)
        button.bezelStyle = .rounded
        button.frame = frame
        return button
    }

    private func rebuildCalculator() {
        guard let panel = calculatorPanel else { return }
        panel.subviews.forEach { $0.removeFromSuperview() }
        let display = NSTextField(labelWithString: calculatorDisplay)
        display.frame = NSRect(x: 0, y: 100, width: 500, height: 30)
        display.setAccessibilityIdentifier("fixture.calculatorDisplay")
        panel.addSubview(display)
        let names = ["Clear", "1", "2", "Multiply", "7", "Equals"]
        for (offset, title) in (calculatorPresses.count.isMultiple(of: 2) ? names : Array(names.reversed())).enumerated() {
            let control = button(title, action: #selector(pressCalculator(_:)), frame: NSRect(x: offset * 86, y: 30, width: 84, height: 34))
            control.setAccessibilityIdentifier("fixture.calculator." + title)
            panel.addSubview(control)
        }
    }

    @objc private func pressCalculator(_ sender: NSButton) {
        calculatorPresses.append(sender.title)
        switch sender.title {
        case "Clear": calculatorDisplay = "0"
        case "Multiply": calculatorDisplay += "×"
        case "Equals":
            let operands = calculatorDisplay.split(separator: "×").compactMap { Int($0) }
            if operands.count == 2 {
                let product = operands[0].multipliedReportingOverflow(by: operands[1])
                calculatorDisplay = product.overflow ? "Overflow" : String(product.partialValue)
            }
        default: calculatorDisplay = calculatorDisplay == "0" ? sender.title : calculatorDisplay + sender.title
        }
        rebuildCalculator() // Every action replaces and reorders the actual AX controls.
        record("calculator-button-action")
    }

    @objc private func incrementPrimary() {
        counter += 1
        status.stringValue = "Primary counter: \(counter); secondary counter: \(secondaryCounter)"
        record("primary-button-action")
    }

    @objc private func quitFromMenu() {
        record("quit-menu-action")
        NSApp.terminate(nil)
    }

    @objc private func incrementSecondary() {
        secondaryCounter += 1
        status.stringValue = "Primary counter: \(counter); secondary counter: \(secondaryCounter)"
        record("secondary-button-action")
    }

    @objc private func resetPrimary() {
        counter = initialCounter
        status.stringValue = "Primary counter: \(counter); secondary counter: \(secondaryCounter)"
        record("primary-counter-explicitly-reset")
    }

    @objc private func createSecondary() {
        if secondary == nil {
            let window = makeWindow(title: "LLMmini Secondary Fixture \(nonce)", origin: NSPoint(x: 700, y: 100))
            window.contentView!.addSubview(button("Increment secondary counter", action: #selector(incrementSecondary), frame: NSRect(x: 300, y: 220, width: 250, height: 34)))
            secondary = window
        }
        secondary!.makeKeyAndOrderFront(nil)
        record("secondary-window-shown")
    }

    @objc private func reparentPrimary() {
        createSecondary()
        // Preserve the old element's screen frame. A valid membership guard
        // must reject it even when role, title and rectangle remain unchanged.
        secondary!.setFrame(primary.frame, display: true)
        primaryButton.removeFromSuperview()
        secondary!.contentView!.addSubview(primaryButton)
        secondary!.makeKeyAndOrderFront(nil)
        record("primary-button-reparented")
    }

    func controlTextDidChange(_ obj: Notification) { observeText() }

    private func observeText() {
        guard field.stringValue != lastText else { return }
        lastText = String(field.stringValue.prefix(4_096))
        record("text-value-observed")
    }

    private func record(_ reason: String) {
        guard !receiptFailed else { return }
        do {
            var identity = stat()
            guard lstat(directory.path, &identity) == 0, identity.st_dev == directoryDevice,
                  identity.st_ino == directoryInode, (identity.st_mode & S_IFMT) == S_IFDIR else {
                throw FixtureError("The fixture receipt directory changed.")
            }
            let event: [String: Any] = ["sequence": events.count + 1, "event": reason,
                "timestamp": Date().timeIntervalSince1970, "primaryCounter": counter,
                "secondaryCounter": secondaryCounter, "text": lastText,
                "primaryControlWindowID": primaryButton?.window?.windowNumber ?? 0]
            guard events.count < 256 else { throw FixtureError("Bounded fixture event limit reached.") }
            events.append(event)
            let value: [String: Any] = ["nonce": nonce, "processID": ProcessInfo.processInfo.processIdentifier,
                "bundleIdentifier": Bundle.main.bundleIdentifier ?? "", "launchSeconds": NSRunningApplication.current.launchDate?.timeIntervalSince1970 ?? 0,
                "processStartSeconds": processStartSeconds, "processStartMicroseconds": processStartMicroseconds,
                "processBirthSource": "proc_pidinfo-PROC_PIDTBSDINFO",
                "primaryWindowID": primary?.windowNumber ?? 0, "secondaryWindowID": secondary?.windowNumber ?? 0,
                "initialCounter": initialCounter, "primaryCounter": counter, "secondaryCounter": secondaryCounter, "text": lastText,
                "primaryControlWindowID": primaryButton?.window?.windowNumber ?? 0, "events": events,
                "inputEvents": inputEvents, "calculatorDisplay": calculatorDisplay,
                "calculatorPresses": calculatorPresses]
            let data = try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys])
            guard data.count <= 1_048_576 else { throw FixtureError("Bounded fixture receipt limit reached.") }
            try data.write(to: receipt, options: .atomic)
        } catch {
            receiptFailed = true
            FileHandle.standardError.write(Data("Fixture receipt failed: \(error)\n".utf8))
            NSApp.terminate(nil)
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        if let inputMonitor { NSEvent.removeMonitor(inputMonitor) }
        timer?.invalidate(); record("terminating")
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

struct FixtureError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

@main
struct FixtureMain {
    @MainActor
    static func main() {
        do {
            let delegate = try FixtureDelegate(arguments: CommandLine.arguments)
            // Bound this disposable target even if its controlling host crashes
            // or AppKit stops servicing Quit. This queue is independent of the
            // application run loop and does not depend on a surviving parent.
            DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 7_200) {
                _exit(124)
            }
            let app = NSApplication.shared
            app.setActivationPolicy(.regular)
            app.delegate = delegate
            app.run()
            withExtendedLifetime(delegate) {}
        } catch {
            FileHandle.standardError.write(Data("Computer fixture refused to launch: \(error)\n".utf8))
            exit(1)
        }
    }
}
