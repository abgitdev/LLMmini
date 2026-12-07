import SwiftUI

/// Shared by the header, inspector and breakdown. Saved receipts decode once
/// per data change on a utility task; a stale decode cannot replace newer data.
@Observable @MainActor
final class SavedContextPresentation {
    private static let instances = NSHashTable<SavedContextPresentation>.weakObjects()
    @ObservationIgnored private let beforeDecode: @Sendable () throws -> Void
    init(beforeDecode: @escaping @Sendable () throws -> Void = {}) { self.beforeDecode = beforeDecode; Self.instances.add(self) }
    static func erase(ids: Set<UUID>) { for cache in instances.allObjects { cache.remove(ids: ids) } }
    func remove(ids: Set<UUID>) {
        let changed = ids.contains { entries[$0] != nil }
        for id in ids { entries.removeValue(forKey: id) }
        for job in workers.values where ids.contains(job.owner) { job.task.cancel() }
        insertionOrder.removeAll { ids.contains($0) }
        if changed { revision &+= 1 }
    }
    #if DEBUG
    var cachedIdentifiers: Set<UUID> { Set(entries.keys) }
    var workerCount: Int { workers.count }
    #endif
    private struct Entry {
        let data: Data; let ticket: UUID; let metricsOnly: Bool; let owner: UUID?
        var started = false
        var context: ContextRunInspection?; var metrics: GenerationRunMetrics?
    }
    @ObservationIgnored private var entries: [UUID: Entry] = [:]
    @ObservationIgnored private var insertionOrder: [UUID] = []
    @ObservationIgnored private var workers: [UUID: (owner: UUID, task: Task<Void, Never>)] = [:]
    private(set) var revision: UInt64 = 0
    @ObservationIgnored private(set) var decodeCount = 0

    func values(id: UUID, data: Data?, metricsOnly: Bool = false, owner: UUID? = nil) -> (ContextRunInspection?, GenerationRunMetrics?) {
        _ = revision
        guard let data, data.count <= 1_024 * 1_024 else { remove(ids: [id]); return (nil, nil) }
        if let entry = entries[id], entry.data == data, entry.metricsOnly == metricsOnly, entry.owner == owner { return (entry.context, entry.metrics) }
        for job in workers.values where job.owner == id { job.task.cancel() }
        insertionOrder.removeAll { $0 == id }; entries.removeValue(forKey: id)
        if entries.count >= 16, let oldest = insertionOrder.first { remove(ids: [oldest]) }
        insertionOrder.append(id)
        entries[id] = Entry(data: data, ticket: UUID(), metricsOnly: metricsOnly, owner: owner)
        decodeCount += 1; startAvailable()
        return (nil, nil)
    }
    private func startAvailable() {
        while workers.count < 2, let id = insertionOrder.first(where: { entries[$0]?.started == false }), let entry = entries[id] {
            entries[id]?.started = true
            let ticket = entry.ticket, data = entry.data, metricsOnly = entry.metricsOnly, owner = entry.owner, beforeDecode = beforeDecode
            let task = Task { [weak self] in
                let worker = Task.detached(priority: .utility) { () -> (ContextRunInspection?, GenerationRunMetrics?) in
                    do {
                        try Task.checkCancellation(); try beforeDecode(); try Task.checkCancellation()
                        let decoder = JSONDecoder(); if let owner { decoder.userInfo[ContextEvidenceArchive.ownerKey] = owner }
                        if metricsOnly { return (nil, try decoder.decode(GenerationRunMetrics.self, from: data)) }
                        let context = try decoder.decode(ContextRunInspection.self, from: data)
                        return (context, GenerationRunMetrics(context))
                    } catch { return (nil, nil) }
                }
                let decoded = await withTaskCancellationHandler { await worker.value } onCancel: { worker.cancel() }
                guard let self else { return }
                self.workers.removeValue(forKey: ticket)
                if !Task.isCancelled, self.entries[id]?.ticket == ticket {
                    self.entries[id]?.context = decoded.0; self.entries[id]?.metrics = decoded.1; self.revision &+= 1
                }
                self.startAvailable()
            }
            workers[ticket] = (id, task)
        }
    }
    func waitForIdle() async {
        while !workers.isEmpty { for worker in Array(workers.values) { await worker.task.value } }
    }
}

@MainActor
enum ContextInspectionPresentation {
    static func breakdownPass(thread: ChatThread, engine: LLMEngine) -> ContextPassInspection? {
        guard let run = snapshot(thread: thread, engine: engine) else { return nil }
        return run.passes.last(where: { $0.tokenBreakdown != nil }) ?? run.passes.last
    }

    static func snapshot(thread: ChatThread, engine: LLMEngine) -> ContextRunInspection? {
        _ = engine.contextInspectionRevision
        if let live = engine.contextInspection, live.threadID == thread.runtimeDescriptor.identity.threadID { return live.snapshot }
        return engine.savedContextPresentation.values(id: thread.runtimeDescriptor.identity.threadID, data: thread.contextInspectionData, owner: thread.runtimeDescriptor.identity.threadID).0
    }
}

/// A cancelled read keeps its sole slot until it joins. Replacement retains
/// only the newest request; older results cannot publish into another run.
@Observable @MainActor
final class ContextEvidencePaging {
    private static let instances = NSHashTable<ContextEvidencePaging>.weakObjects()
    static func erase(owners: Set<UUID>) { for value in instances.allObjects where value.owner.map(owners.contains) == true { value.clear() } }
    @ObservationIgnored private var owner: UUID?
    typealias Reader = @Sendable (ContextEvidenceManifest, Int) async throws -> [ContextEvidenceReceipt]
    private struct Request { let id: UUID; let manifest: ContextEvidenceManifest; let end: Int }
    @ObservationIgnored private let read: Reader
    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var request: Request?
    @ObservationIgnored private var current: UUID?
    private(set) var rows: [ContextEvidenceReceipt]?
    private(set) var nextEnd: Int?
    private(set) var failed = false
    private(set) var loading = false
    init(read: @escaping Reader = { try await ContextEvidenceArchive.readPage($0, offset: $1) }) { self.read = read; Self.instances.add(self) }
    func load(_ manifest: ContextEvidenceManifest, end: Int) {
        guard end > 0, end <= manifest.count else { return }
        let request = Request(id: UUID(), manifest: manifest, end: end)
        owner = manifest.owner
        current = request.id; self.request = request; failed = false; loading = true
        task?.cancel(); startAvailable()
    }
    func clear() {
        current = nil; request = nil; rows = nil; nextEnd = nil; failed = false
        task?.cancel(); loading = task != nil
    }
    private func startAvailable() {
        guard task == nil, let request else { return }
        self.request = nil
        let read = read, offset = max(0, request.end - ContextEvidenceArchive.pageSize)
        task = Task { [weak self] in
            do {
                let page = try await read(request.manifest, offset)
                if let self, !Task.isCancelled, self.current == request.id {
                    self.rows = Array(page.prefix(request.end - offset)); self.nextEnd = offset; self.failed = false
                }
            } catch { if let self, !Task.isCancelled, self.current == request.id { self.failed = true } }
            guard let self else { return }
            self.task = nil
            self.loading = self.request != nil; self.startAvailable()
        }
    }
    func waitForIdle() async { while let task { await task.value } }
}

extension ContextEvidenceReceipt: Identifiable { var id: UUID { metric.id } }

struct ContextInspectionView: View {
    let thread: ChatThread
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(\.dismiss) private var dismiss
    @State private var expandedPassID: UUID?
    @State private var paging = ContextEvidencePaging()
    init(thread: ChatThread, paging: ContextEvidencePaging? = nil) {
        self.thread = thread; _paging = State(initialValue: paging ?? ContextEvidencePaging())
    }

    private var snapshot: ContextRunInspection? { ContextInspectionPresentation.snapshot(thread: thread, engine: runtime.engine) }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("Context inspector").font(.title2)
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            }
            Text("Input text sizes are UTF-8 bytes before the model template. Media and template tokens are not allocated to text blocks. Only measured values are shown.")
                .font(.caption).foregroundStyle(LLMiniUI.inkMuted)
            Group {
                if let snapshot {
                    ScrollView {
                        VStack(alignment: .leading, spacing: 16) {
                            metric("Model loading", seconds: snapshot.modelLoadSeconds)
                            let earlier = paging.rows == nil ? snapshot.omittedPasses : (paging.nextEnd ?? 0)
                            if earlier > 0 {
                                Text("Earlier passes omitted: \(earlier)").foregroundStyle(LLMiniUI.inkMuted)
                            }
                            if snapshot.evidenceFailure == true || snapshot.evidence?.failure != nil || paging.failed { Text("Unavailable").foregroundStyle(LLMiniUI.inkMuted) }
                            if let archive = snapshot.evidence, snapshot.omittedPasses > 0 {
                                HStack {
                                    Button("Show more") { paging.load(archive, end: paging.nextEnd ?? min(snapshot.omittedPasses, archive.count)) }
                                        .disabled(paging.loading || paging.nextEnd == 0)
                                        .accessibilityIdentifier("context.previousPasses")
                                    if paging.rows != nil {
                                        Button("Show less") { paging.clear() }.accessibilityIdentifier("context.recentPasses")
                                    }
                                }.buttonStyle(.link)
                            }
                            let receipts = paging.rows ?? snapshot.passes.map(ContextEvidenceReceipt.init)
                            ForEach(receipts.reversed()) { receipt in
                                DisclosureGroup(isExpanded: Binding(
                                    get: { (expandedPassID ?? receipts.last?.id) == receipt.id },
                                    set: { expandedPassID = $0 ? receipt.id : UUID() }
                                )) {
                                    if let pass = receipt.context { passDetails(pass) }
                                    else {
                                        Text("Unavailable").foregroundStyle(LLMiniUI.inkMuted)
                                        ForEach(GenerationMetricsPresentation.visibleRows(receipt.metric), id: \.id) { row in
                                            LabeledContent(row.title, value: row.value)
                                        }
                                    }
                                } label: {
                                    Text("Pass \(receipt.metric.number) · \(receipt.metric.backend)")
                                }
                            }
                            if snapshot.passes.isEmpty {
                                LLMiniEmptyPanel(
                                    section: String(localized: "Context"),
                                    title: String(localized: "No context measurements yet"),
                                    explanation: String(localized: "Run a prompt to see measured context and timing here.")
                                )
                            }
                        }.frame(maxWidth: .infinity, alignment: .leading)
                    }
                } else {
                    LLMiniEmptyPanel(
                        section: String(localized: "Context"),
                        title: String(localized: "No context measurements yet"),
                        explanation: String(localized: "Run a prompt to see measured context and timing here.")
                    )
                }
            }
        }
        .padding(20)
        .background(LLMiniUI.canvas)
        .frame(minWidth: 540, idealWidth: 650, minHeight: 420, idealHeight: 620)
        .accessibilityIdentifier("context.inspector")
        .onChange(of: snapshot?.runID) { _, _ in paging.clear() }
        .onDisappear { paging.clear() }
    }

    @ViewBuilder private func passDetails(_ pass: ContextPassInspection) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(pass.cache.title).font(.headline)
            if !pass.prepared { Text("Input preparation did not complete.").foregroundStyle(LLMiniUI.inkMuted) }
            if !pass.completed { Text("Final generation measurements unavailable.").foregroundStyle(LLMiniUI.inkMuted) }
            metric("Prefill", seconds: pass.prefillSeconds)
            metric("Time to first token", seconds: pass.firstTokenSeconds)
            metric("Decode", seconds: pass.decodeSeconds)
            LabeledContent("Prompt tokens", value: count(pass.promptTokens))
            LabeledContent("Cached tokens", value: count(pass.reusedTokens))
            LabeledContent("Newly evaluated tokens", value: count(pass.evaluatedTokens))
            LabeledContent("Cached share", value: pass.reusedFraction.map { $0.formatted(.percent.precision(.fractionLength(1))) } ?? String(localized: "Unavailable"))
            if let omitted = pass.omittedHistoryMessages, omitted > 0 {
                Text("History messages omitted: \(omitted)")
            }
            if pass.cachedPrefixNotObserved {
                Text("This pass submitted only the new messages. The internal cached prefix and its block sizes are unavailable.")
                    .font(.caption).foregroundStyle(LLMiniUI.inkMuted)
            }
            if pass.mediaCount > 0 { Text("Media inputs: \(pass.mediaCount)") }
            Divider()
            ForEach(ContextBlockKind.allCases, id: \.self) { kind in
                let blocks = pass.blocks.filter { $0.kind == kind }
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text(kind.title).font(.headline)
                        Spacer()
                        Text("\(blocks.reduce(0) { $0 + $1.sentBytes }) bytes")
                    }
                    ForEach(blocks) { block in
                        HStack(alignment: .top) {
                            VStack(alignment: .leading, spacing: 3) {
                                Text(block.source.title)
                                if block.source.isUntrusted { Text("Untrusted content").font(.caption).foregroundStyle(LLMiniUI.inkMuted) }
                                if block.shortened {
                                    Text("Shortened before submission").font(.caption)
                                }
                                if let original = block.originalBytes, original != block.sentBytes {
                                    Text("Before shortening: \(original) bytes").font(.caption)
                                }
                                if block.shortened, block.originalBytes == nil {
                                    Text("Original size unavailable").font(.caption).foregroundStyle(LLMiniUI.inkMuted)
                                }
                                Text(verbatim: "SHA-256 " + block.sha256)
                                    .font(.system(.caption2, design: .monospaced)).textSelection(.enabled)
                            }
                            Spacer()
                            Text("\(block.sentBytes) bytes").monospacedDigit()
                        }
                    }
                }.padding(.vertical, 4)
            }
        }.padding(.top, 8)
    }

    private func count(_ value: Int?) -> String { value.map(String.init) ?? String(localized: "Unavailable") }
    private func metric(_ title: LocalizedStringKey, seconds: Double?) -> some View {
        LabeledContent(title) {
            if let seconds { Text("\(seconds, specifier: "%.3f") s").monospacedDigit() }
            else { Text("Unavailable").foregroundStyle(LLMiniUI.inkMuted) }
        }
    }
}


/// The runtime panel and speed pill use the same pass-owned token receipts.
/// Ended runs keep their final rate; starting another pass exposes its own zero
/// output while prefill runs, never the previous pass's apparent live speed.
@MainActor
enum GenerationMetricsPresentation {
    struct Row {
        let id: String
        let title: LocalizedStringKey
        let value: String
    }
    static func visibleRows(_ pass: GenerationPassMetrics, locale: Locale = .current, bundle: Bundle = .main) -> [Row] {
        var rows: [Row] = []
        func phase(_ id: String, _ title: LocalizedStringKey, tokens: Int?, seconds: Double?) {
            let count = tokens.map { String(localized: "\($0) tokens", bundle: bundle, locale: locale) }
            let time = seconds.flatMap { $0.isFinite && $0 >= 0 ? String(format: String(localized: "%.2f s", bundle: bundle, locale: locale), locale: locale, $0) : nil }
            let values = [count, time].compactMap { $0 }
            if !values.isEmpty { rows.append(.init(id: id, title: title, value: values.joined(separator: " · "))) }
        }
        phase("step", "Step time", tokens: nil, seconds: pass.wallTime?.totalSeconds)
        phase("prompt", "Prompt", tokens: pass.promptTokens, seconds: nil)
        phase("cache", "Read from cache", tokens: pass.cachedTokens, seconds: nil)
        phase("new", "Newly read", tokens: pass.newTokens, seconds: pass.prefillSeconds ?? pass.wallTime?.seconds["prefill"])
        if (pass.reasoningTokens ?? 0) > 0 || (pass.reasoningSeconds ?? 0) > 0 {
            phase("reasoning", "Thinking", tokens: pass.reasoningTokens, seconds: pass.reasoningSeconds)
        }
        phase("answer", "Answer & tool call", tokens: pass.answerAndToolTokens, seconds: pass.answerAndToolSeconds)
        if let speed = pass.tokensPerSecond, speed > 0 {
            rows.append(.init(id: "speed", title: "Speed", value: String(format: String(localized: "%.1f tok/s", bundle: bundle, locale: locale), locale: locale, speed)))
        }
        if let seconds = pass.toolExecutionSeconds ?? pass.wallTime?.seconds["toolExecution"], seconds > 0.005 {
            phase("tools", "Tool execution", tokens: nil, seconds: seconds)
        }
        if let seconds = pass.wallTime?.seconds["approvalWait"], seconds > 0.005 {
            phase("approvalWait", "Waiting for approval", tokens: nil, seconds: seconds)
        }
        if let seconds = pass.wallTime?.seconds["memoryWait"], seconds > 0.005 {
            phase("memoryWait", "Memory wait", tokens: nil, seconds: seconds)
        }
        if let budget = pass.reasoningBudget, budget > 0 {
            let limit = budget.formatted(.number.locale(locale))
            // The limit that applied to this pass, the chosen one, and whether the pass planned or acted.
            let title: LocalizedStringKey = switch pass.reasoningBudgetKind {
            case .plan: "Reasoning limit · plan"
            case .step: "Reasoning limit · step"
            case nil: "Reasoning limit"
            }
            if let cut = pass.reasoningCutAtToken, cut >= budget {
                rows.append(.init(id: "limit", title: title, value: String(localized: "\(limit) tokens · reached", bundle: bundle, locale: locale)))
            } else if pass.reasoningEnd == .codeGuard {
                rows.append(.init(id: "limit", title: title, value: String(localized: "\(limit) tokens · closed at a code draft", bundle: bundle, locale: locale)))
            } else if pass.reasoningTokens != nil {
                rows.append(.init(id: "limit", title: title, value: String(localized: "\(limit) tokens · not reached", bundle: bundle, locale: locale)))
            }
        }
        if let drafted = pass.draftedTokens, drafted > 0, let accepted = pass.acceptedTokens {
            rows.append(.init(id: "draft", title: "Drafted / accepted",
                             value: "\(drafted) / \(accepted) · \((Double(accepted) / Double(drafted)).formatted(.percent.precision(.fractionLength(1)).locale(locale)))"))
        }
        return rows
    }

    /// Council has no ChatSession counters. Its existing publications refresh
    /// the producer measurements without scheduling a task for every token.
    static func activeCouncilPass(thread: ChatThread, engine: LLMEngine) -> ContextPassInspection? {
        _ = engine.contextInspectionRevision
        guard engine.phase == .generating,
              let recorder = engine.contextInspection,
              recorder.threadID == thread.runtimeDescriptor.identity.threadID,
              let record = thread.runRecords.max(by: { $0.createdAt < $1.createdAt }),
              record.status == .running,
              CouncilExecutionPolicy.isGeneralCouncilState(record.runtimeState),
              let pass = recorder.snapshot.passes.last, pass.prepared else { return nil }
        return pass
    }

    static func metrics(thread: ChatThread, engine: LLMEngine) -> GenerationRunMetrics? {
        _ = engine.generationSpeedSample
        _ = activeCouncilPass(thread: thread, engine: engine)
        if let snapshot = ContextInspectionPresentation.snapshot(thread: thread, engine: engine) { return GenerationRunMetrics(snapshot) }
        if let record = thread.runRecords.max(by: { $0.createdAt < $1.createdAt }) {
            return engine.savedContextPresentation.values(id: record.id, data: record.generationMetricsData, metricsOnly: true, owner: thread.runtimeDescriptor.identity.threadID).1
        }
        return nil
    }
}

/// One quiet numeric block in the existing runtime panel. Inapplicable or
/// unavailable measurements are omitted; no placeholder numbers are invented.
struct GenerationMetricsView: View {
    let thread: ChatThread
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(\.locale) private var locale

    var body: some View {
        Group {
            if let metrics = GenerationMetricsPresentation.metrics(thread: thread, engine: runtime.engine),
               let pass = metrics.passes.last {
                VStack(alignment: .leading, spacing: LLMiniUI.Space.xs) {
                    if metrics.evidenceFailure == true || metrics.evidence?.failure != nil { Text("Unavailable") }
                    Text("Pass \(pass.number) · \(pass.backend)").font(LLMiniType.caption)
                    ForEach(GenerationMetricsPresentation.visibleRows(pass, locale: locale), id: \.id) { metric in
                        row(metric.title, value: metric.value)
                    }
                    if let position = pass.cacheBreakAtToken {
                        row("cache break at", value: String(localized: "token \(position)"))
                    }
                    if pass.backend == "MLX · MTP" || pass.mtpStatus == .ready && (pass.draftedTokens ?? 0) > 0 {
                        RuntimeDetailsNote(text: Text("MTP active"))
                        if pass.mtpStatus == .memoryBudget {
                            RuntimeDetailsNote(text: Text("Speculative decoding paused for memory."))
                        }
                    } else if let status = pass.mtpStatus {
                        RuntimeDetailsNote(text: Text("MTP: \(status.runtimeReason)"))
                    }
                }
                .font(LLMiniType.caption)
                .foregroundStyle(LLMiniUI.textSecondary)
                .monospacedDigit()
                .accessibilityIdentifier("runtime.generationMeasurements")
            }
        }
    }

    private func row(_ label: LocalizedStringKey, value: String) -> some View {
        RuntimeDetailsRow(value: value) { Text(label) }
            .conversationGeometrySurface("runtime-pass-row")
    }
}

struct ContextBreakdownPanel: View {
    let thread: ChatThread
    @Environment(RuntimeCoordinator.self) private var runtime
    var body: some View {
        Group {
            if let pass = ContextInspectionPresentation.breakdownPass(thread: thread, engine: runtime.engine) {
                ContextBreakdownView(pass: pass)
            }
        }
    }
}

enum ContextBreakdownPalette {
    static func distinctiveColor(_ category: ContextTokenCategory) -> NSColor {
        NSColor(name: nil) { appearance in
            let dark = appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
            switch category {
            case .tools: return dark ? NSColor(srgbRed: 1, green: 0.61, blue: 0.35, alpha: 1) : NSColor(srgbRed: 0.835, green: 0.369, blue: 0, alpha: 1)
            case .results: return dark ? NSColor(srgbRed: 0.337, green: 0.706, blue: 0.914, alpha: 1) : NSColor(srgbRed: 0, green: 0.447, blue: 0.698, alpha: 1)
            default: return .secondaryLabelColor
            }
        }
    }
}

struct ContextBreakdownView: View {
    let pass: ContextPassInspection
    private var breakdown: ContextTokenBreakdown? {
        guard let measured = pass.tokenBreakdown else { return nil }
        let total = pass.promptTokens ?? measured.renderedTokens
        if pass.cachedPrefixNotObserved, let cached = pass.reusedTokens,
           cached + measured.renderedTokens == total { return measured.includingCachedPrefix(promptTokens: total) }
        return total == measured.renderedTokens ? measured : nil
    }
    private func color(_ category: ContextTokenCategory) -> Color {
        switch category {
        case .system: LLMiniUI.accent
        case .tools: Color(nsColor: ContextBreakdownPalette.distinctiveColor(.tools))
        case .skills: Color(nsColor: .systemPurple)
        case .project: LLMiniUI.ok
        case .plan: Color(nsColor: .systemTeal)
        case .messages: Color(nsColor: .systemIndigo)
        case .toolCalls: Color(nsColor: .systemBrown)
        case .results: Color(nsColor: ContextBreakdownPalette.distinctiveColor(.results))
        case .reasoning: Color(nsColor: .systemPink)
        case .other, .cached: LLMiniUI.textTertiary
        case .free: LLMiniUI.canvas
        }
    }
    var body: some View {
        VStack(alignment: .leading, spacing: LLMiniUI.Space.xs) {
            Text("Context").font(LLMiniType.section)
            if let breakdown {
                Text("Measured at pass \(pass.number)")
                    .foregroundStyle(LLMiniUI.textSecondary)
                    .accessibilityIdentifier("context.measuredPass")
                let capacity = pass.contextCapacity.flatMap { $0 > 0 ? $0 : nil }
                let barTotal = max(1, breakdown.total, capacity ?? 0)
                let counts = breakdown.counts.merging([.free: max(0, (capacity ?? breakdown.total) - breakdown.total)]) { $1 }
                let categories = ContextTokenCategory.allCases.filter { (counts[$0] ?? 0) > 0 }
                GeometryReader { geometry in
                    HStack(spacing: 1) {
                        ForEach(categories, id: \.self) { kind in
                            Rectangle().fill(color(kind))
                                .overlay { if kind == .free { Rectangle().strokeBorder(LLMiniUI.textTertiary, lineWidth: 1) } }
                                .frame(width: max(0, (geometry.size.width - CGFloat(max(0, categories.count - 1)))
                                    * Double(counts[kind] ?? 0) / Double(barTotal)))
                        }
                    }
                }
                .frame(height: 12)
                .clipShape(RoundedRectangle(cornerRadius: 3))
                .overlay(RoundedRectangle(cornerRadius: 3).strokeBorder(LLMiniUI.outline, lineWidth: 1))
                .accessibilityHidden(true)
                ForEach(categories, id: \.self) { kind in
                    RuntimeDetailsRow(value: (breakdown.approximate && kind != .free && kind != .cached ? "≈ " : "")
                        + String(localized: "\(counts[kind] ?? 0) tokens")
                        + (capacity.map { " · " + (Double(counts[kind] ?? 0) / Double($0)).formatted(.percent.precision(.fractionLength(1))) } ?? "")) {
                        HStack(alignment: .firstTextBaseline, spacing: LLMiniUI.Space.sm) {
                            Circle().fill(color(kind))
                                .overlay { if kind == .free { Circle().strokeBorder(LLMiniUI.textTertiary, lineWidth: 1) } }
                                .frame(width: 7, height: 7).accessibilityHidden(true)
                            Text(kind.title).fixedSize(horizontal: false, vertical: true)
                        }
                    }
                    .accessibilityElement(children: .combine)
                    .accessibilityIdentifier("context.breakdown." + kind.rawValue)
                    .conversationGeometrySurface("runtime-context-row-" + kind.rawValue)
                }
                if let capacity, capacity > 0 {
                    Text("Context window: \(capacity) tokens").foregroundStyle(LLMiniUI.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if let trigger = pass.compactionTrigger {
                    Text("\(max(0, trigger - breakdown.total)) tokens until compaction")
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("context.compactionCountdown")
                }
                if breakdown.approximate {
                    RuntimeDetailsNote(text: Text(LocalizedStringKey(breakdown.usesEngineScaledCount
                        ? "≈ The engine prompt total is measured; section attribution is unavailable."
                        : "≈ Sections use the model tokenizer. Token boundaries are reconciled to the measured prompt total.")))
                        .foregroundStyle(LLMiniUI.textSecondary)
                }
                if (counts[.cached] ?? 0) > 0 {
                    RuntimeDetailsNote(text: Text("Cached prefix tokens are measured; their section attribution is unavailable."))
                        .foregroundStyle(LLMiniUI.textSecondary)
                }
            } else {
                Text("Context breakdown is unavailable for this pass.")
                    .foregroundStyle(LLMiniUI.textSecondary).fixedSize(horizontal: false, vertical: true)
            }
        }
        .font(LLMiniType.caption)
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityIdentifier("runtime.contextBreakdown")
    }
}

struct RuntimeDetailsNote: View {
    let text: Text
    var body: some View {
        text.fixedSize(horizontal: false, vertical: true)
            .conversationGeometrySurface("runtime-note")
    }
}

/// Values share the trailing edge. Long labels wrap in the remaining leading
/// column; only a value too wide for the row needs a separate, wrapped line.
struct RuntimeDetailsRow<Label: View>: View {
    let value: String
    @ViewBuilder var label: Label

    var body: some View {
        RuntimeDetailsRowLayout {
            label.conversationGeometrySurface("runtime-row-label")
            Text(verbatim: value).monospacedDigit().multilineTextAlignment(.trailing)
                .fixedSize(horizontal: false, vertical: true)
                .conversationGeometrySurface("runtime-row-value")
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct RuntimeDetailsRowLayout: Layout {
    private func frames(width: CGFloat, subviews: Subviews) -> [CGRect] {
        let valueSize = subviews[1].sizeThatFits(.unspecified)
        if valueSize.width < width {
            let labelWidth = max(0, width - valueSize.width - LLMiniUI.Space.md)
            let label = subviews[0].dimensions(in: .init(width: labelWidth, height: nil))
            let value = subviews[1].dimensions(in: .unspecified)
            let baseline = max(label[.firstTextBaseline], value[.firstTextBaseline])
            return [
                CGRect(x: 0, y: baseline - label[.firstTextBaseline], width: label.width, height: label.height),
                CGRect(x: width - value.width, y: baseline - value[.firstTextBaseline], width: value.width, height: value.height)
            ]
        }
        let label = subviews[0].sizeThatFits(.init(width: width, height: nil))
        let value = subviews[1].sizeThatFits(.init(width: width, height: nil))
        return [CGRect(origin: .zero, size: label),
            CGRect(x: width - value.width, y: label.height + LLMiniUI.Space.xxs, width: value.width, height: value.height)]
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let width = proposal.width ?? subviews.reduce(LLMiniUI.Space.md) { $0 + $1.sizeThatFits(.unspecified).width }
        let frames = frames(width: width, subviews: subviews)
        return CGSize(width: width, height: frames.map(\.maxY).max() ?? 0)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        for (index, frame) in frames(width: bounds.width, subviews: subviews).enumerated() {
            subviews[index].place(at: .init(x: bounds.minX + frame.minX, y: bounds.minY + frame.minY),
                anchor: .topLeading, proposal: .init(frame.size))
        }
    }
}

/// Shared by the real popover and isolated native specimens.
private struct RuntimeDetailsHeight: PreferenceKey {
    static let defaultValue: CGFloat = 0
    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) { value = max(value, nextValue()) }
}

/// The chat's own bound for the context window: the model's window as it is,
/// or one of the steps below it. A bound only lowers the window; a larger one
/// is the model's own setting, because it can need a memory decision.
struct ContextWindowChoiceRow: View {
    let thread: ChatThread
    /// The window of this chat's model while it is the loaded one.
    let window: Int?
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(ChatStore.self) private var store: ChatStore?
    @State private var error: String?

    static func title(_ tokens: Int, window: Int?) -> String {
        guard tokens > 0 else {
            return window.map { String(localized: "Automatic") + " · " + ContextMeterPresentation.compact($0) }
                ?? String(localized: "Automatic")
        }
        return ContextMeterPresentation.compact(tokens)
    }

    var body: some View {
        if let store {
            HStack(spacing: LLMiniUI.Space.md) {
                Text("Context window").font(LLMiniType.body).foregroundStyle(LLMiniUI.textPrimary)
                Spacer(minLength: 0)
                Picker("Context window", selection: Binding(get: { thread.contextCapTokens }, set: { value in
                    do {
                        try store.updateChatSettings(thread, operation: "save context window") { $0.contextCapTokens = value }
                        error = nil
                    } catch { self.error = error.localizedDescription }
                })) {
                    Text(verbatim: Self.title(0, window: window)).tag(0)
                    ForEach(LLMEngine.contextCapChoices(window: window, selected: thread.contextCapTokens), id: \.self) { tokens in
                        Text(verbatim: Self.title(tokens, window: window)).tag(tokens)
                    }
                }
                .labelsHidden().pickerStyle(.menu).fixedSize()
                .disabled(runtime.runSupervisor.hasActiveRun)
                .accessibilityIdentifier("runtime.contextWindow")
            }
            if let error {
                Text(verbatim: error).font(LLMiniType.caption).foregroundStyle(LLMiniUI.danger)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

struct RuntimeDetailsPanel: View {
    // 366 pt of content at 390 pt: labels wrap beside the trailing value column.
    static let width: CGFloat = 390
    let thread: ChatThread?
    var metricValues: RuntimeMetricValues? = nil
    /// The window of this chat's model while it is the loaded one.
    var contextWindow: Int? = nil
    @State private var contentHeight: CGFloat = 1
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: LLMiniUI.Space.md) {
                Text("Runtime details").font(LLMiniType.section)
                Text("Select a metric for its details and context history.")
                    .fixedSize(horizontal: false, vertical: true)
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                if let thread {
                    ContextWindowChoiceRow(thread: thread, window: contextWindow)
                }
                if let thread, let side = ComparisonRuntimePresentation.latest(thread: thread) {
                    Text(verbatim: (side.id == 0 ? "A" : "B") + " · " + side.modelName)
                        .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                        .accessibilityIdentifier("runtime.comparisonSide")
                }
                EngineStatusView(thread: thread, compact: false, values: metricValues)
                if let thread, ComparisonRuntimePresentation.latest(thread: thread) == nil {
                    ContextBreakdownPanel(thread: thread)
                    Divider()
                    GenerationMetricsView(thread: thread)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .fixedSize(horizontal: false, vertical: true)
            .padding(LLMiniUI.Space.lg)
            .background { GeometryReader { geometry in Color.clear.preference(key: RuntimeDetailsHeight.self, value: geometry.size.height) } }
        }
        .onPreferenceChange(RuntimeDetailsHeight.self) { height in if height > 0 { contentHeight = height } }
        .frame(width: Self.width, height: min(690, contentHeight))
        .background(LLMiniUI.canvas)
    }
}
