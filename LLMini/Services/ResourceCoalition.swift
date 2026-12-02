import Darwin
import Foundation
import OSLog

/// Last-resort containment for descendants whose ancestry and environment have
/// vanished during exec. LaunchServices apps have independent resource coalitions.
/// No command arguments, environment values or executable names are collected.
enum ResourceCoalition {
    typealias Identity = TerminalBackgroundProcesses.Identity

    struct Stamp: Codable, Equatable, Sendable {
        let id: UInt64
        let bootSession: String
        let app: Identity
        let dedicated: Bool
    }

    struct Member: Sendable {
        let identity: Identity
        let uid: uid_t
        let coalition: UInt64?
        var parentPID: pid_t? = nil
    }

    struct SweepResult: Equatable, Sendable {
        let selected: Int
        let remaining: Int
        let verified: Bool
    }

    /// What one sweep may signal. Without `only`: every process of this user
    /// in the coalition except the app, used once Quit is approved and for a
    /// host that no longer runs. With `only`: nothing but the listed processes
    /// and their current children, the rule for every sweep while the app
    /// runs. Protected trees are never signalled either way.
    struct Selection: Equatable, Sendable {
        var only: Set<Identity>? = nil
        var protected: Set<Identity> = []
    }

    // Injectable census/signals keep tests from sweeping their launcher's
    // coalition, and exercise permission failures without special privileges.
    struct System {
        var now: () -> TimeInterval = { ProcessInfo.processInfo.systemUptime }
        var census: (TimeInterval) -> [Member]? = ResourceCoalition.census
        var signal: (pid_t, Int32) -> Int32 = { Darwin.kill($0, $1) }
        var pause: () -> Void = { Thread.sleep(forTimeInterval: 0.01) }
    }

    static func id(of pid: pid_t) -> UInt64? {
        // Darwin proc_pidcoalitioninfo: two IDs followed by three reserved u64s.
        // PROC_PIDCOALITIONINFO (20) is not exposed by the public SDK headers.
        // Require the exact ABI size; unsupported kernels cannot select victims.
        var values = [UInt64](repeating: 0, count: 5)
        let size = Int32(values.count * MemoryLayout<UInt64>.size)
        let bytes = values.withUnsafeMutableBytes { proc_pidinfo(pid, 20, 0, $0.baseAddress, size) }
        return bytes == size && values[0] != 0 ? values[0] : nil
    }

    static func info(_ pid: pid_t) -> proc_bsdinfo? {
        guard pid > 1 else { return nil }
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        guard proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size,
              info.pbi_pid == UInt32(pid) else { return nil }
        return info
    }

    private static func identity(_ info: proc_bsdinfo) -> Identity {
        Identity(pid: pid_t(info.pbi_pid), startSeconds: info.pbi_start_tvsec,
            startMicroseconds: info.pbi_start_tvusec, processGroup: pid_t(info.pbi_pgid))
    }

    static func bootSession() -> String? {
        var bytes = [CChar](repeating: 0, count: 128), size = 128
        guard sysctlbyname("kern.bootsessionuuid", &bytes, &size, nil, 0) == 0,
              size > 1, size <= bytes.count else { return nil }
        return UUID(uuidString: String(cString: bytes))?.uuidString
    }

    static func stamp() -> Stamp? {
        guard let id = id(of: getpid()), let boot = bootSession(), let info = info(getpid()) else { return nil }
        // A CLI/XCTest launch may inherit its parent's coalition. Never sweep
        // a shell, test driver or editor merely because it started this app.
        // Before admitting any app work, require exclusive membership too.
        // Reparenting a CLI launcher to PID 1 does not create a new coalition.
        let members = census(until: ProcessInfo.processInfo.systemUptime + 0.5)
        let dedicated = members.map { members in
            members.filter { $0.coalition == id }.allSatisfy { $0.identity.pid == getpid() }
                && members.contains { $0.identity.pid == getpid() && $0.coalition == id }
        } ?? false
        return Stamp(id: id, bootSession: boot, app: identity(info), dedicated: dedicated)
    }

    static func originIsAlive(_ stamp: Stamp) -> Bool {
        if let info = info(stamp.app.pid) {
            return info.pbi_status != UInt32(SZOMB) && identity(info) == stamp.app
        }
        // EPERM/unreadable metadata cannot establish that an old app is gone.
        return Darwin.kill(stamp.app.pid, 0) == 0 || errno != ESRCH
    }

    static func census(until deadline: TimeInterval) -> [Member]? {
        let capacity = proc_listallpids(nil, 0)
        guard capacity > 0, capacity < 100_000 else { return nil }
        var pids = [pid_t](repeating: 0, count: Int(capacity) + 512)
        let count = pids.withUnsafeMutableBytes { proc_listallpids($0.baseAddress, Int32($0.count)) }
        guard count >= 0, Int(count) < pids.count else { return nil }
        var userPIDs = [pid_t](repeating: 0, count: pids.count)
        let userBytes = userPIDs.withUnsafeMutableBytes {
            proc_listpids(UInt32(PROC_UID_ONLY), getuid(), $0.baseAddress, Int32($0.count))
        }
        guard userBytes > 0, Int(userBytes) < userPIDs.count * MemoryLayout<pid_t>.size,
              Int(userBytes) % MemoryLayout<pid_t>.size == 0 else { return nil }
        let sameUID = Set(userPIDs.prefix(Int(userBytes) / MemoryLayout<pid_t>.size))
        guard sameUID.contains(getpid()) else { return nil }
        var members: [Member] = []
        for pid in pids.prefix(Int(count)) where pid > 1 {
            guard ProcessInfo.processInfo.systemUptime < deadline else { return nil }
            guard let info = info(pid) else {
                if errno == ESRCH { continue }
                // Hardened processes owned by other users can refuse BSD
                // metadata. They cannot be selected. Keep their group as an
                // explicit exclusion rather than requiring extra privileges.
                guard !sameUID.contains(pid) else { return nil }
                let group = getpgid(pid)
                if group < 0, errno == ESRCH { continue }
                members.append(Member(identity: Identity(pid: pid, startSeconds: 0,
                    startMicroseconds: 0, processGroup: max(0, group)), uid: .max, coalition: nil))
                continue
            }
            guard info.pbi_status != UInt32(SZOMB) else { continue }
            let coalition = info.pbi_uid == getuid() ? id(of: pid) : nil
            if info.pbi_uid == getuid(), coalition == nil {
                if errno == ESRCH { continue }
                return nil // includes EPERM: retain journal and report unverified
            }
            members.append(Member(identity: identity(info), uid: info.pbi_uid, coalition: coalition,
                parentPID: pid_t(info.pbi_ppid)))
        }
        return members
    }

    /// The entire census, grace and escalation share a two-second budget.
    /// Groups containing an excluded or outside-coalition process receive only
    /// individual signals, and so does every sweep restricted to a list.
    /// Every signal uses a freshly observed birth/UID/ID.
    static func sweep(_ stamp: Stamp, excluding protected: Set<Identity> = [], only allowed: Set<Identity>? = nil,
                      system: System = .init()) -> SweepResult {
        guard stamp.dedicated, stamp.id > 0, stamp.bootSession == bootSession() else {
            return .init(selected: 0, remaining: 0, verified: false)
        }
        if allowed?.isEmpty == true { return .init(selected: 0, remaining: 0, verified: true) }
        let start = system.now(), deadline = start + 2, termUntil = start + 0.25
        var selected = Set<Identity>(), remaining = 0, emptyPasses = 0
        func trees(of roots: Set<Identity>, in members: [Member]) -> Set<Identity> {
            guard !roots.isEmpty else { return [] }
            let children = Dictionary(grouping: members, by: \.parentPID)
            var result = Set(members.map(\.identity)).intersection(roots)
            var pending = Array(result)
            while let root = pending.popLast() {
                for child in children[root.pid] ?? [] where result.insert(child.identity).inserted {
                    pending.append(child.identity)
                }
            }
            return result
        }
        var exclusions = protected, inclusions = allowed
        func targets(in members: [Member]) -> [Member] {
            // A process seen inside a tree stays in it after its parent exits.
            exclusions.formUnion(trees(of: exclusions, in: members))
            if let listed = inclusions { inclusions = listed.union(trees(of: listed, in: members)) }
            return members.filter { member in
                member.uid == getuid() && member.coalition == stamp.id && member.identity.pid != getpid()
                    && !exclusions.contains(member.identity)
                    && inclusions.map { $0.contains(member.identity) } != false
            }
        }
        for _ in 0..<200 {
            guard system.now() < deadline, let members = system.census(deadline) else {
                return .init(selected: selected.count, remaining: remaining, verified: false)
            }
            let current = targets(in: members)
            selected.formUnion(current.map(\.identity)); remaining = current.count
            if current.isEmpty {
                emptyPasses += 1
                if emptyPasses == 2 { return .init(selected: selected.count, remaining: 0, verified: true) }
            } else {
                emptyPasses = 0
                var groups = Set<pid_t>()
                for target in current {
                    guard system.now() < deadline else { break }
                    // Repeat the census at each signal boundary. A PID/group
                    // may change birth or coalition between earlier scans.
                    guard let fresh = system.census(deadline) else { continue }
                    let eligible = Set(targets(in: fresh).map(\.identity))
                    guard let current = fresh.first(where: { $0.identity == target.identity }),
                          eligible.contains(current.identity) else { continue }
                    let signal = system.now() < termUntil ? SIGTERM : SIGKILL
                    let group = current.identity.processGroup
                    let groupMembers = fresh.filter { $0.identity.processGroup == group }
                    if protected.isEmpty, allowed == nil, group > 1, group != getpgrp(),
                       !fresh.contains(where: { $0.identity.processGroup == 0 }),
                       !groupMembers.isEmpty, groupMembers.allSatisfy({ eligible.contains($0.identity) }) {
                        if groups.insert(group).inserted { _ = system.signal(-group, signal) }
                    } else { _ = system.signal(current.identity.pid, signal) }
                    // ESRCH means it exited. EPERM leaves a survivor for the
                    // final verification; neither error relaxes selection.
                }
            }
            system.pause()
        }
        return .init(selected: selected.count, remaining: remaining, verified: false)
    }

    static func log(_ result: SweepResult) {
        Logger(subsystem: "io.github.abgitdev.llmmini", category: "process-lifecycle")
            .info("Coalition cleanup selected \(result.selected) remaining \(result.remaining) verified \(result.verified)")
    }
}
