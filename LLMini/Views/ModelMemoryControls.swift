import SwiftUI
import AppKit

/// Selection only saves the next load's window; it never starts model work.
struct ModelContextControl: View {
    let model: DiscoveredModel
    var reclaimableBytes: UInt64 = 0
    /// Set while this model is the loaded one: the row shows its real window.
    var loaded: LoadedModelContext? = nil
    @State private var showsContext = false
    @State private var context = 0

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            contextButton
            // A smaller window than asked for is said where the number is.
            if let caption = loaded?.reductionCaption {
                Text(verbatim: caption).font(LLMiniType.caption).foregroundStyle(LLMiniUI.warn)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("model.loadedContextRow")
            }
        }
    }

    private var contextButton: some View {
        Button { showsContext = true } label: {
            HStack(spacing: 4) {
                Text("Context: \(LoadedModelContext.rowTokens(selected: context, loaded: loaded).formatted()) tokens")
                Image(systemName: "slider.horizontal.3")
            }
            .font(LLMiniType.caption)
        }
        .buttonStyle(.plain)
        .foregroundStyle(LLMiniUI.inkMuted)
        .accessibilityIdentifier("model.context")
        .popover(isPresented: $showsContext) {
            ModelContextSlider(model: model, context: $context, reclaimableBytes: reclaimableBytes, loaded: loaded)
                .padding(14).llminiPopoverWidth(300)
        }
        .task(id: model.id) { context = ModelLoadMemory.selectedContext(model: model) }
    }
}

struct ModelContextSlider: View {
    let model: DiscoveredModel
    @Binding var context: Int
    var reclaimableBytes: UInt64 = 0
    var loaded: LoadedModelContext? = nil
    @State private var request: ModelLoadMemory.Request?
    private var choices: [Int] { ModelLoadMemory.contextChoices(model: model, selected: context) }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Context: \(context.formatted()) tokens").font(LLMiniType.bodyStrong)
            Text("Space for your conversation, files and reply.")
                .font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
            Slider(value: Binding(get: {
                Double(choices.firstIndex(of: context) ?? 0)
            }, set: { value in
                let values = choices
                context = values[min(values.count - 1, max(0, Int(value.rounded())))]
                var saved = UserDefaults.standard.dictionary(forKey: ModelLoadMemory.contextKey) ?? [:]
                saved[model.id] = context
                UserDefaults.standard.set(saved, forKey: ModelLoadMemory.contextKey)
                refresh()
            }), in: 0...Double(max(1, choices.count - 1)), step: 1)
            .accessibilityLabel("Context window")
            .accessibilityIdentifier("model.loadContext")
            HStack {
                Text("Minimum · \((choices.first ?? 0).formatted())")
                Spacer()
                Text("Model maximum · \((choices.last ?? 0).formatted())")
            }.font(LLMiniType.micro).foregroundStyle(LLMiniUI.inkMuted)
            if let request {
                Text(request.needsConfirmation
                     ? String(localized: "This context may exceed available memory.")
                     : String(localized: "This context fits the current memory estimate."))
                    .font(LLMiniType.caption)
                    .foregroundStyle(request.needsConfirmation ? LLMiniUI.warn : LLMiniUI.inkMuted)
                Text("Needs ~\(ModelLoadMemory.size(request.required)) of \(ModelLoadMemory.size(request.available ?? 0))")
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
            }
            if let caption = loaded?.reductionCaption {
                Text(verbatim: caption).font(LLMiniType.caption).foregroundStyle(LLMiniUI.warn)
                    .accessibilityIdentifier("model.loadedContext")
            }
            Text("Memory is an estimate. Context changes apply on the next load.")
                .font(LLMiniType.micro).foregroundStyle(LLMiniUI.inkMuted)
        }
        .fixedSize(horizontal: false, vertical: true)
        .task(id: model.id) { refresh() }
    }

    private func refresh() {
        request = ModelLoadMemory.Request(modelName: model.name,
            estimate: ModelLoadMemory.estimate(model: model, context: context),
            policy: .current(), physical: HostMemory.physicalBytes,
            used: ModelLoadMemory.usedExcluding(replacedWeights: reclaimableBytes))
    }
}

struct ModelFitRow: View {
    let model: DiscoveredModel
    /// The loaded model's weights: a load releases it first.
    var reclaimableBytes: UInt64 = 0
    @AppStorage(ModelMemoryPolicy.key) private var policySelection = ModelMemoryPolicy.balanced.rawValue

    private var request: ModelLoadMemory.Request {
        ModelLoadMemory.fittedRequest(model: model,
            policy: ModelMemoryPolicy(rawValue: policySelection) ?? .balanced,
            used: ModelLoadMemory.usedExcluding(replacedWeights: reclaimableBytes))
    }

    var body: some View {
        let status = request
        let capacity = max(1, status.physical)
        let fraction = min(1, Double(status.required) / Double(capacity))
        let needs = ModelLoadMemory.size(status.required)
        let total = ModelLoadMemory.size(status.physical)
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Text("Needs ~\(needs) of \(total)")
                    .font(LLMiniType.metric)
                    .foregroundStyle(LLMiniUI.inkMuted)
                    .lineLimit(1)
                Spacer(minLength: 0)
                if status.gpu?.fitsNoWindow == true {
                    // Load anyway cannot raise Metal's limit; do not suggest it.
                    Text(String(localized: "Too big for this Mac's GPU"))
                        .font(LLMiniType.caption)
                        .foregroundStyle(LLMiniUI.warn)
                        .lineLimit(1)
                } else if status.needsConfirmation {
                    Text(status.exceedsPhysicalMemory
                         ? String(localized: "Too big for this Mac")
                         : String(localized: "Load anyway may be needed"))
                        .font(LLMiniType.caption)
                        .foregroundStyle(LLMiniUI.warn)
                        .lineLimit(1)
                }
            }
            GeometryReader { geometry in
                ZStack(alignment: .leading) {
                    Capsule().fill(LLMiniUI.track)
                    Capsule().fill(status.needsConfirmation || status.gpu?.fitsNoWindow == true ? LLMiniUI.warn : LLMiniUI.accent)
                        .frame(width: geometry.size.width * fraction)
                }
            }
            .frame(height: 4)
        }
        .help(status.explanation)
        .accessibilityIdentifier("model.memoryFit")
    }
}

struct ModelMemorySettingsView: View {
    @AppStorage(ModelMemoryPolicy.key) private var selection = ModelMemoryPolicy.balanced.rawValue
    var body: some View {
        LLMiniSheetSection(title: String(localized: "Model memory")) {
            LLMiniSheetRow(title: String(localized: "Memory reserve"),
                subtitle: String(localized: "Free memory kept for macOS when a model loads. Loading beyond it always asks first.")) {
                Picker("Memory reserve", selection: $selection) {
                    ForEach(ModelMemoryPolicy.allCases, id: \.rawValue) { policy in
                        Text(policy.title).tag(policy.rawValue)
                    }
                }
                .labelsHidden()
                .frame(maxWidth: 180, alignment: .trailing)
                .accessibilityIdentifier("settings.memoryGuardrail")
            }
        }
    }
}

struct ModelMemoryEstimateView: View {
    let model: DiscoveredModel
    @Binding var showsOptions: Bool
    @Environment(RuntimeCoordinator.self) private var runtime
    @State private var context = 0
    @State private var estimate: ModelLoadMemory.Estimate?
    var body: some View {
        DisclosureGroup("Options", isExpanded: $showsOptions) {
            // Bounded and scrollable: the sheet's actions stay visible.
            ScrollView {
            VStack(alignment: .leading, spacing: 6) {
            if let estimate {
                Text(estimate.growthSummary(isGGUF: model.packageFormat == .gguf))
                    .font(LLMiniType.caption).textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                if let calibration = estimate.calibration {
                    Text(calibration.summary).font(LLMiniType.caption)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("model.memoryMeasurement")
                }
                ModelToolProtocolView(model: model).id(model.id)
                if runtime.engine.loadedModel?.id == model.id,
                   let loaded = runtime.engine.effectiveContextTokens, loaded != context {
                    Text("Loaded now with \(loaded.formatted()) tokens. Unload and load again to use \(context.formatted()).")
                        .font(LLMiniType.micro).foregroundStyle(LLMiniUI.warn)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Text("Memory is an estimate. Context changes apply on the next load.")
                    .font(LLMiniType.micro).foregroundStyle(LLMiniUI.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(maxHeight: 230)
        }
        .font(LLMiniType.caption)
        .task(id: model.id) {
            context = ModelLoadMemory.selectedContext(model: model)
            estimate = ModelLoadMemory.estimate(model: model, context: context)
        }
        .onChange(of: context) { old, value in
            guard old > 0, value > 0 else { return }
            var values = UserDefaults.standard.dictionary(forKey: ModelLoadMemory.contextKey) ?? [:]
            values[model.id] = value
            UserDefaults.standard.set(values, forKey: ModelLoadMemory.contextKey)
            estimate = ModelLoadMemory.estimate(model: model, context: value)
        }
    }
    private var choices: [Int] {
        ModelLoadMemory.contextChoices(model: model, selected: context)
    }
}

/// A native sheet belongs to the currently visible picker/composer window, so
/// loads initiated inside another sheet share the same one-load confirmation.
@MainActor
enum ModelMemoryConfirmation {
    static func presentationWindow(key: NSWindow?, main: NSWindow?, windows: [NSWindow]) -> NSWindow? {
        func parent(_ candidate: NSWindow?) -> NSWindow? {
            guard var window = candidate else { return nil }
            while let owner = window.sheetParent { window = owner }
            guard window.isVisible, window.canBecomeMain, !(window is NSPanel) else { return nil }
            return window
        }
        // Preflight suspends before asking. Another application may become key
        // meanwhile, without cancelling the owner's requested model load.
        if let window = parent(key) ?? parent(main) { return window }
        var candidates: [NSWindow] = []
        for candidate in windows {
            if let window = parent(candidate), !candidates.contains(where: { $0 === window }) {
                candidates.append(window)
            }
        }
        // Never attach an approval to an arbitrary conversation window.
        return candidates.count == 1 ? candidates.first : nil
    }
    static let present: ModelLoadMemory.Confirmation = { request in
        guard let window = presentationWindow(key: NSApp.keyWindow, main: NSApp.mainWindow, windows: NSApp.windows),
              !Task.isCancelled else { return .cancel }
        let session = Session(request: request, window: window)
        return await withTaskCancellationHandler(operation: { await session.run() }, onCancel: {
            Task { @MainActor in session.cancel() }
        })
    }

    @MainActor private final class Session {
        let alert = NSAlert()
        let window: NSWindow
        let hasSmaller: Bool
        var cancelled = false
        var continuation: CheckedContinuation<ModelLoadMemory.Decision, Never>?
        init(request: ModelLoadMemory.Request, window: NSWindow) {
            self.window = window
            hasSmaller = request.smallerContext != nil
            // Standard alerts queue behind the model-library sheet. A memory
            // override must be visible before the requested load can continue;
            // NSAlert presents critical alerts above an existing sheet.
            alert.alertStyle = .critical
            alert.messageText = String(localized: "Load \(request.modelName) beyond the memory budget?")
            alert.informativeText = request.explanation
            alert.addButton(withTitle: String(localized: "Cancel"))
            alert.addButton(withTitle: String(localized: "Load anyway"))
            if let smaller = request.smallerContext {
                alert.addButton(withTitle: String(localized: "Load with smaller context (\(smaller) tokens)"))
            }
        }
        func run() async -> ModelLoadMemory.Decision {
            guard !cancelled, !Task.isCancelled else { return .cancel }
            return await withCheckedContinuation { continuation in
                self.continuation = continuation
                alert.beginSheetModal(for: window) { [self] response in
                    let result: ModelLoadMemory.Decision = cancelled ? .cancel
                        : response == .alertSecondButtonReturn ? .loadAnyway
                        : response == .alertThirdButtonReturn && hasSmaller ? .smallerContext : .cancel
                    self.continuation?.resume(returning: result)
                    self.continuation = nil
                }
            }
        }
        func cancel() {
            cancelled = true
            if alert.window.sheetParent != nil { window.endSheet(alert.window, returnCode: .alertFirstButtonReturn) }
        }
    }
}

struct ModelToolProtocolView: View {
    let model: DiscoveredModel
    @State private var useDefault = false
    var body: some View {
        if model.isLoadable || model.externalEngine?.agent != nil {
            // Shows the effective choice, including the automatic one for a
            // package that declares no tool format; only a click is saved.
            Toggle("Use default tool protocol", isOn: Binding(get: { useDefault }, set: { value in
                useDefault = value
                var values = UserDefaults.standard.dictionary(forKey: DefaultToolProtocol.preferenceKey) ?? [:]
                values[model.id] = value
                UserDefaults.standard.set(values, forKey: DefaultToolProtocol.preferenceKey)
            }))
                .font(LLMiniType.caption)
                .accessibilityIdentifier("model.defaultToolProtocol")
                .onAppear { useDefault = DefaultToolProtocol.selected(for: model) }
            if model.externalEngine == nil {
                // Agents-A1-4B forced onto the JSON protocol looped and
                // promised reads it never made; in its own Qwen XML format it
                // read the project and answered in 88-105 s.
                Text(model.capabilities.toolCalling == .declared
                     ? String(localized: "This model has its own tool format, which usually works best: keep this off unless its calls fail.")
                     : String(localized: "This model declares no tool format of its own, so LLMmini's protocol is used."))
                    .font(LLMiniType.micro)
                    .foregroundStyle(model.capabilities.toolCalling == .declared && useDefault ? LLMiniUI.warn : LLMiniUI.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Text("Tool protocol changes apply on the next load. Model compliance must be tested; file and command approvals still apply.")
                .font(LLMiniType.micro).foregroundStyle(LLMiniUI.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}
