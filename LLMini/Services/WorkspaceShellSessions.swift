import AppKit
import Darwin
import Observation
import SwiftUI
import SwiftTerm

/// Interactive terminals belong only to the workspace UI. Their PTYs and
/// scrollback never enter the agent toolbox, model history or chat store.
/// A project's shells live for as long as any window shows that project,
/// whatever the inspector displays: no view appearing or disappearing ever
/// closes one.
@MainActor
final class WorkspaceShellSessions {
    static let shared = WorkspaceShellSessions()

    private var groups: [String: WorkspaceShellGroup] = [:]
    private var shownProjects: [UUID: Set<String>] = [:]
    private var closingTasks: [UUID: Task<Void, Never>] = [:]
    private var shuttingDown = false

    private static func root(_ workspaceURL: URL) -> URL {
        workspaceURL.standardizedFileURL.resolvingSymlinksInPath()
    }

    func group(for workspaceURL: URL) -> WorkspaceShellGroup {
        let root = Self.root(workspaceURL)
        if let existing = groups[root.path] { return existing }
        let group = WorkspaceShellGroup(workspaceURL: root, owner: self)
        groups[root.path] = group
        return group
    }

    /// A window reports the projects of its selected chats, and nothing when
    /// it closes. Once no window shows a project, only a shell nobody used is
    /// closed: one that waits idle at its prompt and never received input
    /// from its user. A shell the user typed into, and a tab with anything
    /// running, stays until the user closes it or quits.
    func setShownProjects(_ projects: [URL], window: UUID) {
        let paths = Set(projects.map { Self.root($0).path })
        let previous = shownProjects.updateValue(paths, forKey: window) ?? []
        if paths.isEmpty { shownProjects[window] = nil }
        for path in previous where !isShown(path) {
            if let group = groups[path] { closeIdleShells(in: group) }
        }
    }

    private func isShown(_ path: String) -> Bool {
        shownProjects.values.contains { $0.contains(path) }
    }

    private func closeIdleShells(in group: WorkspaceShellGroup) {
        let path = group.workspaceURL.path
        if group.tabs.isEmpty { groups[path] = nil }
        for tab in group.tabs where tab.isUnusedAtPrompt {
            let ownsOnlyItsShell = tab.ownsOnlyItsShell
            Task { @MainActor [self] in
                // The process census reads every process of this user.
                let alone = await withCheckedContinuation { (continuation: CheckedContinuation<Bool, Never>) in
                    DispatchQueue.global(qos: .utility).async { continuation.resume(returning: ownsOnlyItsShell()) }
                }
                // The user may have come back or started a command meanwhile.
                guard alone, !isShown(path), groups[path] === group, tab.isUnusedAtPrompt else { return }
                group.closeShell(id: tab.id)
                if group.tabs.isEmpty { groups[path] = nil }
            }
        }
    }

    fileprivate func close(_ tab: WorkspaceShellTab) {
        guard closingTasks[tab.id] == nil else { return }
        closingTasks[tab.id] = Task { @MainActor [self, tab] in
            await tab.stop()
            closingTasks[tab.id] = nil
        }
    }

    fileprivate func canOpenShell(in group: WorkspaceShellGroup) -> Bool {
        !shuttingDown && groups[group.workspaceURL.path] === group
    }

    /// Quit joins the short process-group cleanup, including already closed
    /// tabs whose grace period is still running.
    func shutdown() async {
        shuttingDown = true
        for group in groups.values { group.closeAllShells() }
        let pending = Array(closingTasks.values)
        for task in pending { await task.value }
        shuttingDown = false
    }
}

@MainActor
@Observable
final class WorkspaceShellGroup {
    let workspaceURL: URL
    private(set) var tabs: [WorkspaceShellTab] = []
    var selectedShellID: UUID?

    private var openedInitialShell = false
    private var nextOrdinal = 1
    @ObservationIgnored private weak var owner: WorkspaceShellSessions?

    fileprivate init(workspaceURL: URL, owner: WorkspaceShellSessions) {
        self.workspaceURL = workspaceURL
        self.owner = owner
    }

    func openInitialShellIfNeeded() {
        guard !openedInitialShell else { return }
        openedInitialShell = true
        addShell()
    }

    func addShell() {
        guard owner?.canOpenShell(in: self) == true else { return }
        let tab = WorkspaceShellTab(workspaceURL: workspaceURL, ordinal: nextOrdinal)
        nextOrdinal += 1
        tabs.append(tab)
        selectedShellID = tab.id
    }

    func closeShell(id: UUID) {
        guard let index = tabs.firstIndex(where: { $0.id == id }) else { return }
        let tab = tabs.remove(at: index)
        if selectedShellID == id {
            selectedShellID = tabs.isEmpty ? nil : tabs[min(index, tabs.count - 1)].id
        }
        owner?.close(tab)
    }

    fileprivate func closeAllShells() {
        let closing = tabs
        tabs.removeAll()
        selectedShellID = nil
        for tab in closing { owner?.close(tab) }
    }
}

@MainActor
final class WorkspaceShellTab: NSObject, @preconcurrency LocalProcessTerminalViewDelegate {
    let id = UUID()
    let title: String
    fileprivate let terminalView: WorkspaceShellTerminal
    private let processIdentity: WorkspaceShellProcessIdentity?
    private let shellPath: String
    private let processLaunch: TerminalBackgroundProcesses.Launch?
    private let registry: TerminalBackgroundProcesses
    private var cleanup: Task<Void, Never>?
    private var colorScheme: ColorScheme?
    private var stopping = false
    private var showedCompletion = false
    private var processFinished = false

    init(workspaceURL: URL, ordinal: Int, registry: TerminalBackgroundProcesses = .shared) {
        self.registry = registry
        title = String(localized: "Shell") + " \(ordinal)"
        terminalView = WorkspaceShellTerminal(frame: CGRect(x: 0, y: 0, width: 640, height: 400))
        terminalView.font = NSFont.monospacedSystemFont(
            ofSize: NSFont.preferredFont(forTextStyle: .body).pointSize, weight: .regular)
        terminalView.getTerminal().changeHistorySize(10_000)
        terminalView.getTerminal().options.kittyImageCacheLimitBytes = 8 * 1_024 * 1_024

        let shell = Self.loginShellPath()
        shellPath = shell
        var environment = ProcessInfo.processInfo.environment
        environment["TERM"] = "xterm-256color"
        environment["SHELL"] = shell
        environment["PWD"] = workspaceURL.path
        if environment["HOME"] == nil { environment["HOME"] = NSHomeDirectory() }
        if environment["USER"] == nil { environment["USER"] = NSUserName() }
        let ticket = try? registry.beginLaunch(role: .helper)
        processLaunch = ticket
        if let ticket { environment[ticket.environmentEntry.0] = ticket.environmentEntry.1 }
        let launch = WorkspaceShellLaunch.arguments(workspace: workspaceURL, shell: shell)
        let view = terminalView
        if let ticket { try? registry.launch(ticket) {
        view.startProcess(executable: OwnedProcessLaunchGate.helperURL.path,
            args: ["--owned-exec", "/bin/zsh"] + launch,
            environment: environment.keys.sorted().map { "\($0)=\(environment[$0]!)" },
            execName: "llmini-project-shell", currentDirectory: workspaceURL.path)
        } }
        let launchError = errno
        let observed: Bool
        if let ticket { observed = registry.observeLaunchRoot(ticket, pid: view.process.shellPid) }
        else { observed = false }
        processIdentity = WorkspaceShellProcessIdentity.read(terminalView.process.shellPid)
        super.init()
        terminalView.processDelegate = self
        if terminalView.process.running, observed, let ticket {
            // Canonical PTY input delivers one newline, consumed by the helper
            // before exec. No control byte reaches the interactive shell.
            let release: [UInt8] = [10]
            do { try registry.launch(ticket) { terminalView.process.send(data: release[...]) } }
            catch { Task { await stop() } }
        } else if terminalView.process.running { Task { await stop() } }
        if !terminalView.process.running {
            let detail = launchError == EPERM || launchError == EACCES
                ? WorkspacePrivacyAccess.guidance(for: workspaceURL.path) : String(cString: strerror(launchError))
            terminalView.feed(text: "\r\n\(shell): \(detail)\r\n")
        }
    }

    #if DEBUG
    func sendLifecycleProofCommand(_ command: String) {
        terminalView.process.send(data: Array((command + "\r").utf8)[...])
    }
    #endif

    /// A shell its user sent anything to is never closed for them: it can
    /// hold a changed directory, exported variables or an activated
    /// environment that no look at its processes reveals.
    fileprivate var isUnusedAtPrompt: Bool { !terminalView.receivedUserInput && waitsAtPrompt }

    /// The shell has exited, or its line editor waits for input at the prompt:
    /// the shell is the terminal's foreground process group and the terminal
    /// is in the editor's non-canonical mode. A loop of builtins, a `read`,
    /// a program that replaced the shell with `exec` and any state that
    /// cannot be read all count as busy.
    private var waitsAtPrompt: Bool {
        guard let root = processIdentity, root.isLive, !processFinished else { return true }
        let terminal = terminalView.process.childfd
        var modes = termios()
        guard terminal >= 0, tcgetattr(terminal, &modes) == 0, modes.c_lflag & tcflag_t(ICANON) == 0 else { return false }
        let foreground = tcgetpgrp(terminal)
        return foreground > 1 && foreground == getpgid(root.pid) && root.runs(shellPath)
    }

    /// True only when closing the tab cannot end anything its user started.
    /// A background job, a child in another session, a detached program that
    /// still carries the tab's launch marker and an incomplete census all
    /// answer false, and the tab stays open.
    fileprivate var ownsOnlyItsShell: @Sendable () -> Bool {
        let root = processIdentity, launch = processLaunch, registry = registry
        return {
            guard let root, root.isLive else { return true }
            guard WorkspaceShellProcessIdentity.ownedProcesses(root: root, known: []) == [root] else { return false }
            guard let launch else { return true }
            return registry.hasLiveMembers(of: launch, besidesRoot: root.pid) == false
        }
    }

    private static func loginShellPath() -> String {
        if let account = getpwuid(getuid()), let value = account.pointee.pw_shell {
            let path = String(cString: value)
            if path.hasPrefix("/"), FileManager.default.isExecutableFile(atPath: path) { return path }
        }
        if let path = ProcessInfo.processInfo.environment["SHELL"],
           path.hasPrefix("/"), FileManager.default.isExecutableFile(atPath: path) { return path }
        return "/bin/zsh"
    }

    fileprivate func applyAppearance(_ scheme: ColorScheme) {
        guard colorScheme != scheme else { return }
        colorScheme = scheme
        let appearance = NSAppearance(named: scheme == .dark ? .darkAqua : .aqua)!
        terminalView.appearance = appearance
        appearance.performAsCurrentDrawingAppearance {
            terminalView.nativeForegroundColor = LLMiniUI.Native.ink.usingColorSpace(.deviceRGB)!
            terminalView.nativeBackgroundColor = NSColor(LLMiniUI.canvas).usingColorSpace(.deviceRGB)!
            terminalView.caretColor = terminalView.nativeForegroundColor
            terminalView.layer?.backgroundColor = terminalView.nativeBackgroundColor.cgColor
            let colors: [NSColor] = [
                NSColor(LLMiniUI.inkMuted), NSColor(LLMiniUI.danger), NSColor(LLMiniUI.ok),
                NSColor(LLMiniUI.warn), NSColor(LLMiniUI.accent), .systemPurple, .systemTeal,
                NSColor(LLMiniUI.ink),
            ]
            let bright = colors.map {
                $0.blended(withFraction: 0.15, of: scheme == .dark ? .white : .black) ?? $0
            }
            terminalView.installColors((colors + bright).map { color in
                let rgb = color.usingColorSpace(.sRGB)!
                return SwiftTerm.Color(
                    red: UInt16(min(max(rgb.redComponent, 0), 1) * 65_535),
                    green: UInt16(min(max(rgb.greenComponent, 0), 1) * 65_535),
                    blue: UInt16(min(max(rgb.blueComponent, 0), 1) * 65_535))
            })
        }
        terminalView.needsDisplay = true
    }

    func stop() async {
        if let cleanup { await cleanup.value; return }
        stopping = true
        let registry = registry, launch = processLaunch, root = processIdentity
        let initial = root.map { WorkspaceShellProcessIdentity.ownedProcesses(root: $0, known: []) } ?? []
        if root?.isLive == true { terminalView.terminate() }
        let task = Task { @MainActor [self] in
            _ = await Task.detached(priority: .utility) {
                guard let launch else { return true }
                var owned = initial
                WorkspaceShellProcessIdentity.signalGroups(owned, signal: SIGHUP)
                let stopped = await registry.terminateLaunchAndWait(launch)
                if let root { owned.formUnion(WorkspaceShellProcessIdentity.ownedProcesses(root: root, known: owned)) }
                WorkspaceShellProcessIdentity.signalGroups(owned, signal: SIGKILL)
                registry.finishLaunch(launch)
                return stopped
            }.value
            // Every stop caller shares this bounded native cleanup.
            // Child exit can precede final output delivery and DispatchIO's
            // cleanup callback, which closes the PTY before publishing -1.
            let clock = ContinuousClock()
            let deadline = clock.now.advanced(by: .seconds(2))
            while (!processFinished && processIdentity != nil || terminalView.process.childfd >= 0),
                  clock.now < deadline {
                do { try await Task.sleep(for: .milliseconds(10)) }
                catch { break }
            }
            if terminalView.process.childfd >= 0 {
                // A callback queue may never run. Retire the tab without
                // closing a descriptor still owned by DispatchIO: its cleanup
                // retains that ownership and publishes -1 only after close.
                terminalView.process.closePseudoTerminal()
            }
            terminalView.processDelegate = nil
        }
        cleanup = task
        await task.value
    }

    func sizeChanged(source: LocalProcessTerminalView, newCols: Int, newRows: Int) {}
    func setTerminalTitle(source: LocalProcessTerminalView, title: String) {}
    func hostCurrentDirectoryUpdate(source: TerminalView, directory: String?) {}
    func processTerminated(source: TerminalView, exitCode: Int32?) {
        processFinished = true
        guard !stopping, !showedCompletion else { return }
        showedCompletion = true
        // Palette entry zero follows the app's muted text color in both themes.
        source.feed(text: "\r\n\u{1b}[0;30m\(String(localized: "[Process completed]"))\u{1b}[0m\r\n")
        Task { await stop() }
    }
}

/// Stable process identities keep tab cleanup from signalling a recycled PID.
private struct WorkspaceShellProcessIdentity: Hashable, Sendable {
    let pid: pid_t
    let startSeconds: UInt64
    let startMicroseconds: UInt64

    static func read(_ pid: pid_t) -> Self? {
        guard let info = info(pid), info.pbi_status != UInt32(SZOMB) else { return nil }
        return Self(pid: pid, startSeconds: info.pbi_start_tvsec, startMicroseconds: info.pbi_start_tvusec)
    }

    private static func info(_ pid: pid_t) -> proc_bsdinfo? {
        guard pid > 1 else { return nil }
        var value = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        guard proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &value, size) == size,
              value.pbi_pid == UInt32(pid) else { return nil }
        return value
    }

    var isLive: Bool { Self.read(pid) == self }

    /// Whether this process still executes the given program file.
    func runs(_ executable: String) -> Bool {
        var path = [CChar](repeating: 0, count: 4 * Int(MAXPATHLEN))
        guard proc_pidpath(pid, &path, UInt32(path.count)) > 0, isLive else { return false }
        return URL(fileURLWithPath: String(cString: path)).resolvingSymlinksInPath().path
            == URL(fileURLWithPath: executable).resolvingSymlinksInPath().path
    }

    static func ownedProcesses(root: Self, known: Set<Self>) -> Set<Self> {
        var owned = Set(known.filter(\.isLive))
        if root.isLive { owned.insert(root) }

        // forkpty makes the login shell the session leader. Include foreground
        // and background job groups, even if a job has been disowned. If that
        // PID has been reused, never enumerate the new process's session.
        let currentRoot = info(root.pid)
        if currentRoot == nil || (currentRoot?.pbi_start_tvsec == root.startSeconds
            && currentRoot?.pbi_start_tvusec == root.startMicroseconds) {
            let needed = proc_listallpids(nil, 0)
            if needed > 0 {
                var pids = [pid_t](repeating: 0, count: Int(needed) + 64)
                let written = pids.withUnsafeMutableBytes {
                    proc_listallpids($0.baseAddress, Int32($0.count))
                }
                for pid in pids.prefix(min(max(Int(written), 0), pids.count))
                where pid > 1 && getsid(pid) == root.pid {
                    if let identity = read(pid) { owned.insert(identity) }
                }
            }
        }
        // Also retain children that deliberately created a separate session.
        for parent in Array(owned) where parent.isLive {
            for pid in GitChildControl.descendantProcessIDs(of: parent.pid) {
                if let identity = read(pid) { owned.insert(identity) }
            }
        }
        return owned
    }

    static func signalGroups(_ owned: Set<Self>, signal: Int32) {
        var signalledGroups = Set<pid_t>()
        for identity in owned where identity.isLive {
            if let info = info(identity.pid),
               info.pbi_start_tvsec == identity.startSeconds,
               info.pbi_start_tvusec == identity.startMicroseconds {
                let group = pid_t(info.pbi_pgid)
                if group > 1, group != getpgrp(), signalledGroups.insert(group).inserted {
                    Darwin.kill(-group, signal)
                }
            }
            if identity.isLive { Darwin.kill(identity.pid, signal) }
        }
    }
}

/// A project shell's terminal that knows whether its user ever sent it
/// anything. Keys and pastes reach the shell through the view. Mouse and
/// focus reports come from the emulator, as do its own answers to a program's
/// queries (device attributes, cursor position), so an answer is recognised
/// by its moment: it is sent while host output is being interpreted.
/// Everything else counts as the user's input. The app's own writes go to
/// the process directly and never pass here.
final class WorkspaceShellTerminal: LocalProcessTerminalView {
    private(set) var receivedUserInput = false
    private var interpretsHostOutput = false
    private var forwardsEmulatorData = false

    override func dataReceived(slice: ArraySlice<UInt8>) {
        interpretsHostOutput = true
        defer { interpretsHostOutput = false }
        super.dataReceived(slice: slice)
    }

    override func send(source: Terminal, data: ArraySlice<UInt8>) {
        forwardsEmulatorData = true
        defer { forwardsEmulatorData = false }
        super.send(source: source, data: data)
    }

    override func send(source: TerminalView, data: ArraySlice<UInt8>) {
        if !(forwardsEmulatorData && interpretsHostOutput) { receivedUserInput = true }
        super.send(source: source, data: data)
    }
}

/// Detaching or hiding the right panel does not end the workspace-owned PTY.
@MainActor
struct WorkspaceShellTerminalView: NSViewRepresentable {
    let tab: WorkspaceShellTab
    let colorScheme: ColorScheme

    func makeNSView(context: Context) -> WorkspaceShellTerminalHost {
        tab.applyAppearance(colorScheme)
        return WorkspaceShellTerminalHost(terminal: tab.terminalView)
    }

    func updateNSView(_ nsView: WorkspaceShellTerminalHost, context: Context) {
        tab.applyAppearance(colorScheme)
    }
}

/// SwiftUI lays a newly mounted view out through an empty frame before its
/// real one. Passed on, that would resize the PTY to two columns, reflow the
/// scrollback away and send every program in the tab a window change. The
/// terminal keeps its last real size until its host has one.
final class WorkspaceShellTerminalHost: NSView {
    private static let smallestArea = CGSize(width: 80, height: 40)
    private let terminal: LocalProcessTerminalView

    init(terminal: LocalProcessTerminalView) {
        self.terminal = terminal
        super.init(frame: .zero)
        clipsToBounds = true
        addSubview(terminal)
    }

    required init?(coder: NSCoder) { return nil }

    override func setFrameSize(_ newSize: NSSize) {
        super.setFrameSize(newSize)
        guard newSize.width >= Self.smallestArea.width, newSize.height >= Self.smallestArea.height else { return }
        terminal.frame = bounds
    }
}


/// SwiftTerm's PTY child does not report a failed chdir. Check it again in the
/// child before starting the login shell, so failure cannot use an inherited cwd.
enum WorkspaceShellLaunch {
    static let script = #"builtin cd -- "$1" || { printf '%s\n' "$3" >&2; exit 1; }; exec -a "$4" "$2" -l -i"#
    static func arguments(workspace: URL, shell: String) -> [String] {
        ["-f", "-c", script, "llmini-project-shell", workspace.path, shell,
         WorkspacePrivacyAccess.guidance(for: workspace.path), "-" + URL(fileURLWithPath: shell).lastPathComponent]
    }
}
