import SwiftUI

/// Chats removed from the sidebar. Restore returns a chat as it was; Delete
/// Permanently erases it from this Mac and cannot be undone.
struct ArchiveView: View {
    var embedded = false
    let store: ChatStore
    let onRestore: (Set<ChatThread>) -> Void
    let onDeletePermanently: @MainActor (Set<ChatThread>) async throws -> String

    @Environment(\.dismiss) private var dismiss
    @State private var pendingDeletion: ArchiveDeletionRequest?
    @State private var erasureMessage: String?
    @State private var isErasing = false

    var body: some View {
        let threads = store.archivedThreads
        VStack(spacing: 0) {
            if !embedded {
                LLMiniSheetHeader(title: String(localized: "Archive"),
                    scope: threads.isEmpty ? nil : String(localized: "Chats: \(threads.count)"))
                Divider()
                ScrollView { archivedList.padding(20) }
            } else { archivedList }
            if let erasureMessage {
                Text(erasureMessage)
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.textSecondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 20)
                    .padding(.bottom, 12)
                    .accessibilityIdentifier("archive.erasureStatus")
            }
            if embedded {
                deletionActions
                    .padding(.top, 12)
            } else {
            LLMiniSheetFooter(note: String(localized: "Delete Permanently erases a chat from this Mac. It cannot be undone.")) {
                deletionActions
                LLMiniPrimaryButton(title: String(localized: "Done")) { dismiss() }
                    .keyboardShortcut(.defaultAction)
            }
            }
        }
        .frame(width: embedded ? nil : 620, height: embedded ? nil : 520)
        .background(LLMiniUI.surfaceBase)
        .onAppear {
            guard erasureMessage == nil else { return }
            switch store.erasureOutcome {
            case .busy?, .failed?:
                erasureMessage = String(localized: "Erasure pending (\(store.erasureDetail?.shortCode ?? "pending")). LLMmini will retry before opening chats at the next launch.")
            default:
                break
            }
        }
        .confirmationDialog(
            pendingDeletion?.title ?? "",
            isPresented: Binding(
                get: { pendingDeletion != nil },
                set: { if !$0 { pendingDeletion = nil } }
            ),
            presenting: pendingDeletion
        ) { request in
            Button(request.actionTitle, role: .destructive) {
                pendingDeletion = nil
                isErasing = true
                erasureMessage = String(localized: "Erasing…")
                Task { @MainActor in
                    defer { isErasing = false }
                    do {
                        erasureMessage = try await onDeletePermanently(request.threads)
                    } catch {
                        erasureMessage = String(localized: "Deletion could not finish: \(error.localizedDescription)")
                    }
                }
            }
        } message: { request in
            Text(request.message)
        }
    }

    private var archivedList: some View {
        VStack(alignment: .leading, spacing: 10) {
            if store.archivedThreads.isEmpty { emptyState }
            else {
                ForEach(store.archivedThreads) { thread in
                    ArchivedChatRow(thread: thread, onRestore: { onRestore([thread]) },
                        onDelete: { confirmDeletion([thread]) }).disabled(isErasing)
                }
            }
        }
    }

    @ViewBuilder private var deletionActions: some View {
        if store.archivedThreads.count > 1 {
            LLMiniSecondaryButton(title: String(localized: "Delete All Permanently…"), isDestructive: true) {
                confirmDeletion(Set(store.archivedThreads))
            }
            .disabled(isErasing)
            .accessibilityIdentifier("archive.deleteAll")
        }
    }

    private func confirmDeletion(_ threads: Set<ChatThread>) {
        do {
            pendingDeletion = ArchiveDeletionRequest(
                threads: threads, memoryFactCount: try store.memoryFactCount(savedBy: threads)
            )
        } catch {
            erasureMessage = String(localized: "Deletion could not be prepared: \(error.localizedDescription)")
        }
    }

    private var emptyState: some View {
        VStack(alignment: .leading, spacing: 8) {
            Label("The Archive is empty", systemImage: "archivebox")
                .font(LLMiniType.section)
            Text("Chats you remove from the sidebar wait here. Restore brings a chat back; Delete Permanently erases it.")
                .font(LLMiniType.body)
                .foregroundStyle(LLMiniUI.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .llminiSurface(cornerRadius: LLMiniUI.Radius.lg)
    }
}

private struct ArchiveDeletionRequest {
    let threads: Set<ChatThread>
    let memoryFactCount: Int

    var message: String {
        let content = String(localized: "Messages, run history, file checkpoints, scheduled tasks and the chat's document index are erased from this Mac. Model work stops first. This cannot be undone.")
        guard memoryFactCount > 0 else { return content }
        if threads.count == 1 {
            return content + "\n" + String(localized: "Also deletes \(memoryFactCount) memory facts this chat saved.")
        }
        return content + "\n" + String(localized: "Also deletes \(memoryFactCount) memory facts these chats saved.")
    }

    var title: String {
        if threads.count == 1, let thread = threads.first {
            return String(localized: "Delete “\(thread.displayTitle)” permanently?")
        }
        return String(localized: "Delete \(threads.count) chats permanently?")
    }

    var actionTitle: String {
        threads.count == 1 ? String(localized: "Delete Permanently") : String(localized: "Delete \(threads.count) Chats Permanently")
    }
}

private struct ArchivedChatRow: View {
    let thread: ChatThread
    let onRestore: () -> Void
    let onDelete: () -> Void

    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            Image(systemName: thread.projectPath == nil ? "bubble.left" : "folder")
                .foregroundStyle(LLMiniUI.textSecondary)
                .frame(width: 16)
            VStack(alignment: .leading, spacing: 3) {
                Text(thread.displayTitle)
                    .font(LLMiniType.controlStrong)
                    .lineLimit(1)
                Text(details)
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.textSecondary)
                    .lineLimit(1)
            }
            Spacer(minLength: 8)
            LLMiniSecondaryButton(title: String(localized: "Restore"), action: onRestore)
                .help("Return this chat to the sidebar")
            LLMiniSecondaryButton(title: String(localized: "Delete Permanently…"), isDestructive: true, action: onDelete)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .llminiSurface(cornerRadius: LLMiniUI.Radius.lg)
    }

    private var details: String {
        var parts: [String] = []
        if let archivedAt = thread.archivedAtStorage {
            parts.append("Archived \(archivedAt.formatted(date: .abbreviated, time: .shortened))")
        }
        let count = thread.messages.count
        parts.append(count == 1 ? "1 message" : "\(count) messages")
        if let path = thread.projectPath?.trimmingCharacters(in: .whitespacesAndNewlines), !path.isEmpty {
            parts.append(URL(fileURLWithPath: path).lastPathComponent)
        }
        if thread.isTemporary {
            parts.append("Temporary: gone when LLMmini quits")
        }
        return parts.joined(separator: " · ")
    }
}
