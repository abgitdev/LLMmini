import SwiftUI
import AppKit
import PDFKit

struct KnowledgeSettingsView: View {
    let thread: ChatThread
    let application: KnowledgeApplicationCoordinator
    let routing: ChatModelRouting
    var chooseSourceOnAppear = false
    @Environment(\.dismiss) private var dismiss
    @State private var state: KnowledgeStoredState?
    @State private var failure: String?
    @State private var task: Task<Void, Never>?
    @State private var pendingDeletion: Deletion?
    private enum Deletion: String, Identifiable { case index, folder; var id: String { rawValue } }
    private var chat: ChatRuntimeIdentity { thread.runtimeDescriptor.identity }
    private var busy: Bool { task != nil || application.busy }
    private var height: CGFloat { min(620, max(360, (NSScreen.main?.visibleFrame.height ?? 720) - 96)) }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("Ask about documents").font(LLMiniType.section)
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            }
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    Text("Works with text, Markdown, code, PDF text layers and DOCX. No extra model is needed.")
                    Text((try? application.storage(chat)) == .temporary ? String(localized: "Temporary: index and excerpts remain in bounded memory until deletion or quit.") : String(localized: "Local: the bounded index is stored with this conversation until you delete it."))
                        .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                    KnowledgeSourceFolderControls(path: state?.binding?.root.path, busy: busy, choose: chooseFolder, remove: { pendingDeletion = .folder })
                    Text("The first question builds the index automatically. You can also attach a document.")
                        .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                    DisclosureGroup("Optional semantic search") {
                        VStack(alignment: .leading, spacing: 8) {
                            Text(state?.backend == .e5 ? (state?.encoderSelection?.package.root.path ?? String(localized: "No encoder package selected")) : String(localized: "Built-in search")).textSelection(.enabled)
                            if state?.backend == .e5 {
                                Button("Use built-in search") {
                                    do { try application.selectLexical(chat: chat); failure = nil; reload() }
                                    catch { failure = error.localizedDescription }
                                }.disabled(busy || routing.owners.isRetrievalTextMode)
                            }
                            Text("Select an existing MLX E5 package with 384 dimensions and mean/L2 pooling. No model is downloaded.")
                                .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                            Button("Choose encoder package…") { chooseEncoder() }
                                .disabled(busy || routing.owners.isRetrievalTextMode || routing.owners.isComparisonMode)
                                .conversationGeometrySurface("documents-encoder")
                        }.frame(maxWidth: .infinity, alignment: .leading)
                    }.conversationGeometrySurface("documents-semantic-options")
                    if state?.backend == .e5 {
                      GroupBox("Answer model") {
                        VStack(alignment: .leading, spacing: 8) {
                            Text((try? routing.choice(for: thread))?.use == .retrievalText
                                ? String(localized: "This conversation uses its selected native model for Knowledge answers.")
                                : String(localized: "Choose Documents in the composer, then select the answer model."))
                            if routing.owners.isRetrievalTextMode {
                                Button("Load answer model") { perform { try await application.enableAndLoad(for: thread) } }.disabled(busy)
                                Button("Unload answer model and end Knowledge mode") { perform { try await application.disable() } }.disabled(busy)
                            } else {
                                Button("Enable Knowledge and load answer model") { perform { try await application.enableAndLoad(for: thread) } }
                                    .disabled(busy || (try? routing.choice(for: thread))?.use != .retrievalText)
                                    .conversationGeometrySurface("documents-enable")
                                Text("The selected answer model can stay loaded across questions. Source files remain read-only.")
                                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                            }
                        }.frame(maxWidth: .infinity, alignment: .leading)
                      }
                    } else if routing.owners.isRetrievalTextMode {
                        HStack {
                            Text("Answer model")
                            Spacer()
                            Button("Unload") { perform { try await application.disable() } }.disabled(busy)
                        }
                    }
                    HStack {
                        Button(state?.generation == nil ? String(localized: "Build index") : String(localized: "Refresh index")) { perform { try await application.refresh(chat: chat) } }
                            .disabled(busy || state?.binding == nil || (state?.backend == .e5 && !routing.owners.isRetrievalTextMode))
                        if state?.generation != nil {
                            Button("Delete index…", role: .destructive) { pendingDeletion = .index }.disabled(busy)
                        }
                    }
                    if let generation = state?.generation {
                        Text("\(generation.documents.count) documents · \(generation.chunks.count) passages · \(generation.skipped.count) skipped")
                        if !generation.skipped.isEmpty {
                            ForEach(Array(generation.skipped.prefix(20).enumerated()), id: \.offset) { _, skipped in
                                Text("\(skipped.path): \(skipped.displayReason)").font(LLMiniType.caption)
                            }
                            if generation.skipped.count > 20 { Text("More skipped entries are recorded in this index.").font(LLMiniType.caption) }
                        }
                        if generation.scanIncomplete == true {
                            Text("More files were not scanned. Narrow the folder to include them.")
                                .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                        }
                        Text("Close this panel and ask a text question. Retrieved source buttons appear beneath the answer. Refresh after changing source files.")
                    }
                    if let failure { Text(failure).foregroundStyle(LLMiniUI.critical).textSelection(.enabled) }
                }.frame(maxWidth: .infinity, alignment: .leading)
            }
            if busy {
                HStack { ProgressView().controlSize(.small); Text("Preparing Knowledge…")
                    Spacer(); Button("Cancel") { task?.cancel(); application.requestCancellation() } }
            }
        }.padding(20).frame(width: 560, height: height)
        .onAppear {
            reload()
            if chooseSourceOnAppear, state?.binding == nil { chooseFolder() }
        }
        .onChange(of: application.revision) { _, _ in reload() }
        .onDisappear { task?.cancel() }
        .alert(item: $pendingDeletion) { deletion in
            Alert(title: Text(deletion == .index ? String(localized: "Delete this index?") : String(localized: "Remove this Knowledge folder?")),
                message: Text("This removes derived vectors and retained source excerpts for this chat. Existing messages and source files remain. Old source buttons will be unavailable until a new matching receipt is created."),
                primaryButton: .destructive(Text(deletion == .index ? String(localized: "Delete index") : String(localized: "Remove folder"))) {
                    do {
                        if deletion == .index { try application.deleteIndex(chat: chat) }
                        else { try application.removeFolder(chat: chat) }
                        failure = nil; reload()
                    } catch { failure = error.localizedDescription }
                }, secondaryButton: .cancel())
        }
    }
    private func reload() {
        do { state = try application.state(chat) } catch { failure = error.localizedDescription }
    }
    private func pickDirectory(_ title: String) -> URL? {
        let panel = NSOpenPanel(); panel.title = title; panel.canChooseDirectories = true
        panel.canChooseFiles = false; panel.allowsMultipleSelection = false; panel.canCreateDirectories = false
        return panel.runModal() == .OK ? panel.url : nil
    }
    private func chooseFolder() {
        guard !busy, let url = pickDirectory(String(localized: "Source folder")) else { return }
        perform {
            try await application.requestSourceFolderAccess(url)
            try application.selectFolder(url, chat: chat)
        }
    }
    private func chooseEncoder() {
        guard !busy, let url = pickDirectory(String(localized: "Choose existing local encoder package")) else { return }
        perform { try await application.selectEncoder(url, chat: chat) }
    }
    private func perform(_ operation: @escaping @MainActor () async throws -> Void) {
        guard !busy else { return }; failure = nil
        task = Task { @MainActor in
            defer { task = nil; reload() }
            do { try await operation() } catch { failure = error.localizedDescription }
        }
    }
}

struct KnowledgeCitationButtons: View {
    let data: Data?
    let identity: ChatRuntimeIdentity?
    @Environment(\.knowledgeApplication) private var application
    @State private var preview: PreviewItem?
    @State private var failure: String?
    @State private var previewTask: Task<Void, Never>?
    @State private var previewRevision = UUID()
    private struct PreviewItem: Identifiable { let id = UUID(); let title: String; let value: KnowledgePreview }
    private var reference: KnowledgeCitationReference? { try? KnowledgeCitationReference.decode(data) }
    var body: some View {
        if let reference, !reference.labels.isEmpty {
            VStack(alignment: .leading, spacing: 5) {
                Text("Retrieved sources").font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                ForEach(reference.labels, id: \.citationID) { label in
                    Button("[\(label.citationID)] \(label.relativePath) · \(label.locator.label)") {
                        previewTask?.cancel()
                        let revision = UUID(); previewRevision = revision
                        previewTask = Task { @MainActor in
                            defer { if previewRevision == revision { previewTask = nil } }
                            do {
                                guard let application, let identity else { throw KnowledgeError.unavailable }
                                let value = try await application.preview(reference: reference, citationID: label.citationID,
                                    for: identity)
                                try Task.checkCancellation()
                                guard previewRevision == revision else { return }
                                preview = .init(title: label.relativePath + " · " + label.locator.label, value: value); failure = nil
                            } catch is CancellationError {} catch {
                                if previewRevision == revision { failure = String(localized: "This source is unavailable or has changed. Refresh Knowledge before asking again.") }
                            }
                        }
                    }.buttonStyle(.link).font(LLMiniType.caption).disabled(previewTask != nil)
                        .conversationGeometrySurface("knowledge-source-\(label.citationID)")
                }
                if let failure { Text(failure).font(LLMiniType.caption).foregroundStyle(LLMiniUI.critical) }
            }.sheet(item: $preview) { item in KnowledgeSourcePreview(title: item.title, value: item.value).id(item.id) }
                .onDisappear { previewTask?.cancel(); previewTask = nil; previewRevision = UUID() }
                .onChange(of: data) { _, _ in previewTask?.cancel(); previewTask = nil; previewRevision = UUID(); preview = nil }
                .onChange(of: identity) { _, _ in previewTask?.cancel(); previewTask = nil; previewRevision = UUID(); preview = nil }
        }
    }
}
private struct KnowledgeSourcePreview: View {
    let title: String; let value: KnowledgePreview
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack { Text(title).lineLimit(2); Spacer(); Button("Done") { dismiss() }.keyboardShortcut(.cancelAction).conversationGeometrySurface("knowledge-preview-done") }
            switch value {
            case .text(let text, _): ScrollView { Text(text).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading) }
            case .pdf(let data, let page): KnowledgePDFPage(data: data, page: page)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }.padding(20).frame(width: 680, height: min(620, max(360, (NSScreen.main?.visibleFrame.height ?? 720) - 96)))
    }
}
private final class KnowledgePageImageView: NSImageView {
    override var intrinsicContentSize: NSSize {
        NSSize(width: NSView.noIntrinsicMetric, height: NSView.noIntrinsicMetric)
    }
}
private struct KnowledgePDFPage: View {
    let data: Data; let page: Int
    @State private var image: NSImage?
    var body: some View {
        KnowledgePageImage(image: image).task(id: page) {
            let bytes = data, ordinal = page
            let worker = Task.detached(priority: .userInitiated) { () throws -> Data? in
                try Task.checkCancellation()
                guard let document = PDFDocument(data: bytes), let target = document.page(at: ordinal - 1) else { return nil }
                let result = target.thumbnail(of: NSSize(width: 960, height: 1280), for: .mediaBox).tiffRepresentation
                try Task.checkCancellation(); return result
            }
            do {
                let result = try await withTaskCancellationHandler { try await worker.value } onCancel: { worker.cancel() }
                try Task.checkCancellation(); image = result.flatMap { NSImage(data: $0) }
            } catch {}
        }
    }
}
private struct KnowledgePageImage: NSViewRepresentable {
    let image: NSImage?
    func makeNSView(context: Context) -> NSImageView {
        let view = KnowledgePageImageView(); view.imageScaling = .scaleProportionallyUpOrDown; return view
    }
    func updateNSView(_ view: NSImageView, context: Context) {
        // Bounded rendering of exactly this page. PDF actions/links are never mounted.
        view.image = image
    }
}
private struct KnowledgeUnavailableEnvironmentKey: EnvironmentKey { static let defaultValue: String? = nil }
extension EnvironmentValues {
    var knowledgeUnavailableReason: String? {
        get { self[KnowledgeUnavailableEnvironmentKey.self] }
        set { self[KnowledgeUnavailableEnvironmentKey.self] = newValue }
    }
}


struct KnowledgeSourceFolderControls: View {
    let path: String?
    let busy: Bool
    let choose: () -> Void, remove: () -> Void
    var body: some View {
        GroupBox("Source folder") {
            VStack(alignment: .leading, spacing: 8) {
                Text(path ?? String(localized: "No Knowledge folder selected")).textSelection(.enabled)
                Button("Choose folder…") { choose() }.disabled(busy)
                if path != nil {
                    Button("Remove folder…", role: .destructive) { remove() }.disabled(busy)
                }
            }.frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}
