import SwiftUI
import AppKit

struct ModelEvaluationsView: View {
    let runtime: RuntimeCoordinator?
    @State private var showsExam = false
    @Environment(\.dismiss) private var dismiss
    @State private var directory: URL?
    @State private var rows: [ModelEvaluations.Row] = []
    @State private var selection: ModelEvaluations.Identity?
    @State private var failure: ModelEvaluations.ReadError?
    @State private var loading = false
    @State private var reloadID = UUID()

    init(directory: URL? = nil, runtime: RuntimeCoordinator? = nil) {
        _directory = State(initialValue: directory)
        self.runtime = runtime
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Model evaluations").font(.title2)
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            }
            Text("Different package, source or skill fingerprints remain separate.")
                .font(.caption).foregroundStyle(LLMiniUI.inkMuted)
            HStack {
                if runtime != nil { Button("Personal model exam") { showsExam = true } }
                Button("Choose exam results folder…", action: chooseDirectory)
                Button("Refresh") { reloadID = UUID() }.disabled(directory == nil || loading)
                if loading { ProgressView().controlSize(.small) }
            }
            if let directory {
                Text(verbatim: directory.path).font(.caption).foregroundStyle(LLMiniUI.inkMuted)
                    .lineLimit(1).truncationMode(.middle).help(directory.path)
            }
            if let failure {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Cannot read evaluations.").font(.headline)
                    Text(failure.kind.title)
                    Text(verbatim: failure.file.path).font(.caption).textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                }.frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
            } else if loading {
                ContentUnavailableView("Loading…", systemImage: "tablecells")
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if directory == nil {
                // The window opens empty, so it has to say what folder it wants.
                ContentUnavailableView {
                    Label("No results folder chosen", systemImage: "tablecells")
                } description: {
                    Text("Choose the folder a personal model exam wrote its results into. Every …-evaluation.json inside it is read, including subfolders.")
                } actions: {
                    Button("Choose exam results folder…", action: chooseDirectory)
                }.frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if rows.isEmpty {
                ContentUnavailableView("No exam results in this folder", systemImage: "tablecells",
                                       description: Text("This folder holds no …-evaluation.json record."))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                Table(rows, selection: $selection) {
                    TableColumn("Model") { row in
                        VStack(alignment: .leading) {
                            Text(verbatim: row.id.model).lineLimit(1)
                            Text(verbatim: row.id.packageFingerprint.map { String($0.prefix(12)) } ?? "—")
                                .font(.caption.monospaced()).foregroundStyle(LLMiniUI.inkMuted)
                        }.help(row.id.packageFingerprint ?? String(localized: "Unavailable"))
                    }.width(min: 90, ideal: 115, max: 180)
                    TableColumn("Task") { row in
                        VStack(alignment: .leading) {
                            Text(verbatim: row.id.task).lineLimit(1)
                            Text(verbatim: String(row.id.sourceRevision.prefix(8)) + "/" + String(row.id.sourceFingerprint.prefix(12)))
                                .font(.caption.monospaced()).foregroundStyle(LLMiniUI.inkMuted)
                        }.help(row.id.sourceRevision + "/" + row.id.sourceFingerprint)
                    }.width(min: 110, ideal: 140, max: 210)
                    TableColumn("Passed / runs") { row in
                        Text(verbatim: "\(row.passed) / \(row.records.count)")
                    }.width(min: 70, ideal: 85, max: 120)
                    TableColumn("Mean seconds") { row in
                        Text(row.meanSeconds, format: .number.precision(.fractionLength(2)))
                    }.width(min: 70, ideal: 85, max: 120)
                    TableColumn("Calls / failed") { row in
                        Text(verbatim: "\(row.toolCalls) / \(row.failedToolCalls)")
                    }.width(min: 80, ideal: 95, max: 120)
                }.frame(minHeight: 100, idealHeight: 150, maxHeight: 190)
                if let row = rows.first(where: { $0.id == selection }), let directory {
                    EvaluationRowDetails(row: row, directory: directory)
                }
            }
        }
        .padding(20)
        .llminiSheetSize(minWidth: 680, idealWidth: 900, minHeight: 480, idealHeight: 700)
        .background(LLMiniUI.canvas)
        .accessibilityIdentifier("model.evaluations")
        .task(id: reloadID) { await reload() }
        .sheet(isPresented: $showsExam) {
            if let runtime {
                PersonalModelEvaluationView(runtime: runtime) { result in
                    if let result { directory = result; reloadID = UUID() }
                }
            }
        }
    }

    private func chooseDirectory() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true; panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.begin { response in
            guard response == .OK, let url = panel.url else { return }
            directory = url; reloadID = UUID()
        }
    }

    @MainActor private func reload() async {
        guard let directory else { return }
        let request = reloadID
        rows = []; selection = nil; failure = nil; loading = true
        let access = directory.startAccessingSecurityScopedResource()
        defer { if access { directory.stopAccessingSecurityScopedResource() } }
        let worker = Task.detached(priority: .userInitiated) { try ModelEvaluations.read(directory: directory) }
        do {
            let result = try await withTaskCancellationHandler { try await worker.value } onCancel: { worker.cancel() }
            guard !Task.isCancelled, request == reloadID else { return }
            rows = result; selection = result.first?.id; loading = false
        } catch {
            guard !Task.isCancelled, request == reloadID else { return }
            failure = error as? ModelEvaluations.ReadError ?? .init(kind: .unreadable, file: directory)
            loading = false
        }
    }
}

private struct EvaluationRowDetails: View {
    let row: ModelEvaluations.Row
    let directory: URL

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                LabeledContent("Package fingerprint") {
                    Text(verbatim: row.id.packageFingerprint ?? String(localized: "Unavailable"))
                }
                if let skill = row.id.skillFingerprint { LabeledContent("Skill fingerprint") { Text(verbatim: skill) } }
                LabeledContent("Source revision") { Text(verbatim: row.id.sourceRevision) }
                LabeledContent("Source fingerprint") { Text(verbatim: row.id.sourceFingerprint) }
                Divider()
                ForEach(row.records) { record in
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Label(record.verdict == "noOracle" ? "No oracle" : (record.passed ? "Passed" : "Failed"), systemImage: record.verdict == "noOracle" ? "questionmark.circle" : (record.passed ? "checkmark.circle" : "xmark.circle"))
                            Text(record.durationSeconds, format: .number.precision(.fractionLength(2)))
                            Spacer()
                            Button("Show record in Finder") {
                                if ModelEvaluations.contained(record.file, in: directory), FileManager.default.fileExists(atPath: record.file.path) {
                                    NSWorkspace.shared.activateFileViewerSelecting([record.file])
                                }
                            }
                        }
                        Text(verbatim: record.id).font(.caption.monospaced()).foregroundStyle(LLMiniUI.inkMuted)
                        if !record.passed, let reason = record.failureReason {
                            Text(verbatim: reason).fixedSize(horizontal: false, vertical: true)
                        }
                        ForEach(Array(record.evidence.enumerated()), id: \.offset) { _, path in
                            HStack {
                                Text(verbatim: path).lineLimit(2).truncationMode(.middle)
                                Spacer()
                                if ModelEvaluations.evidenceURL(path, record: record, directory: directory) != nil {
                                    Button("Show evidence in Finder") {
                                        if let url = ModelEvaluations.evidenceURL(path, record: record, directory: directory) {
                                            NSWorkspace.shared.activateFileViewerSelecting([url])
                                        }
                                    }
                                } else { Text("Unavailable").foregroundStyle(LLMiniUI.inkMuted) }
                            }
                        }
                    }.padding(.vertical, 6)
                    Divider()
                }
            }
            .font(.caption).textSelection(.enabled)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.trailing, 10)
        }
    }
}

private extension ModelEvaluations.ReadError.Kind {
    var title: LocalizedStringKey {
        switch self {
        case .invalidRecord: "Invalid evaluation record. No results were loaded."
        case .duplicateRun: "Duplicate run ID. No results were loaded."
        case .limit: "Evaluation folder exceeds reading limits. Choose a smaller folder."
        case .unreadable: "An evaluation file could not be read."
        }
    }
}
