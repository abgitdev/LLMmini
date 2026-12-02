import Foundation
import Observation

/// Notification removal and DispatchSource cancellation are thread safe.
/// This token owns them independently of ModelResourceState actor isolation.
private final class ModelSystemMonitoring {
    let thermalObserver: NSObjectProtocol
    let memoryPressure: DispatchSourceMemoryPressure?
    init(thermalObserver: NSObjectProtocol, memoryPressure: DispatchSourceMemoryPressure?) {
        self.thermalObserver = thermalObserver; self.memoryPressure = memoryPressure
    }
    deinit {
        NotificationCenter.default.removeObserver(thermalObserver)
        memoryPressure?.cancel()
    }
}

/// Local scheduling observations. This does not attempt to throttle GPU work
/// already submitted to MLX, llama.cpp or another application.
@Observable
@MainActor
final class ModelResourceState {
    enum AdmissionError: LocalizedError {
        case thermal
        var errorDescription: String? {
            String(localized: "New model work is deferred while this Mac cools down. Try again after cooling.")
        }
    }
    static let sustainedPressureSeconds: TimeInterval = 10
    private(set) var thermalState: ProcessInfo.ThermalState = .nominal
    private(set) var sustainedMemoryPressure = false
    @ObservationIgnored var thermalSource: () -> ProcessInfo.ThermalState = { .nominal }
    @ObservationIgnored var uptime: () -> TimeInterval = { ProcessInfo.processInfo.systemUptime }
    @ObservationIgnored private var pressureBeganAt: TimeInterval?
    @ObservationIgnored private var pressureRecheck: Task<Void, Never>?
    @ObservationIgnored private var monitoring: ModelSystemMonitoring?
    private(set) var fallbackMemoryPressure = false

    var delaysHeavyWork: Bool { thermalState == .serious || thermalState == .critical }

    func refreshThermalState() { thermalState = thermalSource() }

    func requireHeavyWorkAdmission() throws {
        refreshThermalState()
        if delaysHeavyWork { throw AdmissionError.thermal }
    }

    func noteSystemMemoryPressure(_ pressured: Bool) {
        fallbackMemoryPressure = pressured
        observeMemoryPressure(pressured)
    }

    func observeMemoryPressure(_ pressured: Bool) {
        let now = uptime()
        if pressured {
            if pressureBeganAt == nil {
                pressureBeganAt = now
                pressureRecheck = Task { @MainActor [weak self] in
                    do { try await Task.sleep(for: .seconds(Self.sustainedPressureSeconds), tolerance: .seconds(1)) }
                    catch { return }
                    self?.pressureRecheck = nil
                    self?.observeMemoryPressure(true)
                }
            }
            sustainedMemoryPressure = now - (pressureBeganAt ?? now) >= Self.sustainedPressureSeconds
        } else {
            pressureRecheck?.cancel()
            pressureRecheck = nil
            pressureBeganAt = nil
            sustainedMemoryPressure = false
        }
    }

    func startSystemMonitoring(needsMemoryPressureSource: Bool = false) {
        guard monitoring == nil else { return }
        thermalSource = { ProcessInfo.processInfo.thermalState }
        // Foundation requires reading thermalState before subscribing.
        refreshThermalState()
        let thermalObserver = NotificationCenter.default.addObserver(
            forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in self?.refreshThermalState() }
        }
        var memoryPressure: DispatchSourceMemoryPressure?
        if needsMemoryPressureSource {
            let source = DispatchSource.makeMemoryPressureSource(eventMask: [.normal, .warning, .critical], queue: .main)
            source.setEventHandler { [weak self, weak source] in
                guard let source else { return }
                let pressured = source.data.contains(.warning) || source.data.contains(.critical)
                Task { @MainActor [weak self] in
                    self?.noteSystemMemoryPressure(pressured)
                }
            }
            memoryPressure = source
            source.resume()
        }
        monitoring = ModelSystemMonitoring(thermalObserver: thermalObserver, memoryPressure: memoryPressure)
    }
}
