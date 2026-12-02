import Darwin
import Foundation
import Metal
import MLX

/// Collected at a joined boundary. These sequential OS counters carry a single
/// sampling time, not a claim of an atomic cross-subsystem snapshot.
enum NativeMLXRuntimeTelemetry {
#if DEBUG
    /// Task-scoped fixture telemetry, including checkpoint restore admission.
    /// Physical acceptance tests leave this unset and retain OS measurements.
    @TaskLocal static var snapshotForTesting: NativeMLXMemoryPlanner.Snapshot?
#endif
    static let runtimeWorkspaceReserveBytes: UInt64 = 3 * 1_024 * 1_024 * 1_024
    static func snapshot(reserveBytes: UInt64) -> NativeMLXMemoryPlanner.Snapshot {
#if DEBUG
        if let snapshotForTesting { return snapshotForTesting }
#endif
        var pressureValue: Int32 = 0
        var size = MemoryLayout.size(ofValue: pressureValue)
        let pressureResult = sysctlbyname("kern.memorystatus_vm_pressure_level", &pressureValue, &size, nil, 0)
        let pressure: NativeMLXMemoryPlanner.Pressure = pressureResult != 0 ? .unknown
            : pressureValue == 1 ? .normal : pressureValue == 2 ? .warning
            : pressureValue == 4 ? .critical : .unknown
        var footprint = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout.size(ofValue: footprint) / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &footprint) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        let end = MemoryLayout<task_vm_info_data_t>.offset(of: \.phys_footprint)
            .map { $0 + MemoryLayout.size(ofValue: footprint.phys_footprint) }
        let validFootprint = result == KERN_SUCCESS && end.map { Int(count) * MemoryLayout<integer_t>.size >= $0 } == true
        var swap = xsw_usage(); size = MemoryLayout.size(ofValue: swap)
        let swapResult = sysctlbyname("vm.swapusage", &swap, &size, nil, 0)
        let vm = SystemMemoryMetrics.vmStatistics()
        var snapshot = NativeMLXMemoryPlanner.Snapshot(physicalBytes: HostMemory.physicalBytes,
            usedPhysicalBytes: SystemMemoryMetrics.usedPhysicalBytes(),
            allocatorActiveBytes: UInt64(max(0, Memory.activeMemory)),
            allocatorCacheBytes: UInt64(max(0, Memory.cacheMemory)), reserveBytes: reserveBytes,
            recommendedWorkingSetBytes: HostMemory.recommendedWorkingSetBytes,
            processFootprintBytes: validFootprint ? UInt64(footprint.phys_footprint) : nil,
            pressure: pressure, sampledAt: Date(), swapUsedBytes: swapResult == 0 ? swap.xsu_used : nil,
            compressorBytes: vm.map { UInt64($0.compressor_page_count) * UInt64(getpagesize()) })
        snapshot.runtimeReserveBytes = runtimeWorkspaceReserveBytes
        return snapshot
    }
}

/// Host capacity and working-set inputs shared by model admission and MLX telemetry.
enum HostMemory {
    static let actualPhysicalBytes = ProcessInfo.processInfo.physicalMemory

    static var physicalBytes: UInt64 {
#if DEBUG
        if let tier = tierForTesting ?? benchTier { return tier.physicalBytes }
#endif
        return actualPhysicalBytes
    }

    static var recommendedWorkingSetBytes: UInt64? {
#if DEBUG
        if let tier = tierForTesting ?? benchTier { return tier.workingSetBytes }
#endif
        return MTLCreateSystemDefaultDevice()?.recommendedMaxWorkingSetSize
    }

    /// Locked ballast has already reduced real headroom. Subtract its measured
    /// size from used bytes so the virtual capacity does not charge it twice.
    static func measuredUsage(_ actualUsed: UInt64) -> UInt64 {
#if DEBUG
        if let tier = tierForTesting ?? benchTier {
            return actualUsed - min(actualUsed, tier.lockedBallastBytes)
        }
#endif
        return actualUsed
    }

#if DEBUG
    struct Tier: Equatable, Sendable {
        let physicalBytes: UInt64
        let workingSetBytes: UInt64
        let lockedBallastBytes: UInt64

        init(physicalBytes: UInt64, workingSetPercent: UInt64, lockedBallastBytes: UInt64 = 0) {
            precondition((1...100).contains(workingSetPercent))
            self.physicalBytes = physicalBytes
            self.workingSetBytes = physicalBytes / 100 * workingSetPercent
            self.lockedBallastBytes = lockedBallastBytes
        }
    }

    @TaskLocal static var tierForTesting: Tier?

    // The physical benchmark launches a separate process for each task.
    // Its measurement must also apply to detached model and tool workers.
    static let benchMeasurements: BenchMeasurements? = {
        let env = ProcessInfo.processInfo.environment
        guard AppLaunchPolicy.isIsolatedTestHost(environment: env), env["LLMINI_N18_BENCH"] != nil else { return nil }
        return BenchMeasurements()
    }()

    final class BenchMeasurements: @unchecked Sendable {
        private let lock = NSLock()
        private var pieces: [String: Int] = [:]
        private var stages: [String: Int] = [:]
        private var peak = 0

        func recordPrefill(tokens: Int, bits: Int?) {
            let precision = bits.map(String.init) ?? "off"
            lock.withLock { pieces["\(precision)/\(tokens)", default: 0] += 1 }
        }

        func recordDecision(_ stage: String) { lock.withLock { stages[stage, default: 0] += 1 } }
        func recordPeak(_ bytes: Int) { lock.withLock { peak = max(peak, bytes) } }
        var prefillPieces: [String: Int] { lock.withLock { pieces } }
        var decisions: [String: Int] { lock.withLock { stages } }
        var peakActiveBytes: Int { lock.withLock { peak } }
    }

    static let benchTier: Tier? = {
        let env = ProcessInfo.processInfo.environment
        let capacity: UInt64 = 16 * 1_024 * 1_024 * 1_024
        guard AppLaunchPolicy.isIsolatedTestHost(environment: env), env["LLMINI_N18_BENCH"] != nil,
              env["LLMINI_N18_TIER"] == "tier16", actualPhysicalBytes == capacity * 2,
              let percent = UInt64(env["LLMINI_N18_METAL_PERCENT"] ?? ""), [67, 78].contains(percent),
              UInt64(env["LLMINI_N18_LOCKED_BYTES"] ?? "") == capacity else { return nil }
        return Tier(physicalBytes: capacity, workingSetPercent: percent, lockedBallastBytes: capacity)
    }()
#endif
}
