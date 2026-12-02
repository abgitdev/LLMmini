import SwiftUI

struct ModelResourceStatusView: View {
    @Environment(\.scenePhase) private var scenePhase
    let runtime: RuntimeCoordinator
    var secondary: RuntimeCoordinator?
    @State private var unloadError: String?

    private var showsStatus: Bool {
        runtime.resources.delaysHeavyWork || runtime.resources.sustainedMemoryPressure
            || runtime.watchdogNotice != nil || secondary?.watchdogNotice != nil
    }

    var body: some View {
        if showsStatus {
            VStack(alignment: .leading, spacing: 6) {
                if runtime.resources.delaysHeavyWork {
                    Text("Waiting for this Mac to cool down. New model work will continue automatically; this does not limit all GPU activity.")
                }
                if runtime.resources.sustainedMemoryPressure {
                    Text("Low memory. An unused model can be unloaded.")
                    Text("\(runtime.engine.systemMemoryUsedGB, specifier: "%.2f") GB used of \(Double(HostMemory.physicalBytes) / 1_073_741_824, specifier: "%.0f") GB")
                        .monospacedDigit()
                        .task(id: scenePhase) {
                            guard scenePhase == .active else { return }
                            await runtime.monitorVisibleMemory()
                        }
                }
                modelStatus(runtime)
                if let secondary { modelStatus(secondary) }
                if let unloadError { Text(verbatim: unloadError).foregroundStyle(LLMiniUI.critical) }
            }
            .font(LLMiniType.caption)
            .foregroundStyle(LLMiniUI.textPrimary)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 16)
            .padding(.vertical, 8)
            .background(LLMiniUI.surfaceRaised)
            .accessibilityIdentifier("runtime.resources")
        }
    }

    @ViewBuilder
    private func modelStatus(_ owner: RuntimeCoordinator) -> some View {
        if let notice = owner.watchdogNotice {
            Text(verbatim: owner.watchdogModelName ?? "")
                .fontWeight(.semibold)
            switch notice {
            case .offerUnload:
                Text("Model stopped making progress. You can unload it after the task stops.")
            case .unloading:
                Text("Waiting for task cleanup before unloading the model after two consecutive watchdog stops.")
            case .unloaded:
                Text("Model unloaded after two consecutive watchdog stops.")
            case .releasePending:
                Text("Model release is still pending. Wait for native work to finish.")
            }
        }
        if owner.canUnloadForResources,
           owner.resources.sustainedMemoryPressure || owner.watchdogNotice == .offerUnload {
            HStack {
                Text(verbatim: owner.engine.loadedModel?.name ?? "")
                Button("Unload") {
                    Task { @MainActor in
                        do { try await owner.unloadForResources(); unloadError = nil }
                        catch { unloadError = error.localizedDescription }
                    }
                }
                .accessibilityIdentifier("runtime.resources.unload")
            }
        }
    }
}
