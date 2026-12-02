import AppKit
import SwiftUI

/// Receives drags for a whole conversation pane without taking its mouse events.
final class AttachmentDropView: NSView {
    var acceptance = IncomingAttachments.Acceptance(canAttach: false, supportsImages: false)
    var store = AgentAttachmentStore.shared
    var onTargetChange: ((Bool) -> Void)?
    var deliver: ((IncomingAttachmentDelivery) -> Void)?

    override init(frame: NSRect) {
        super.init(frame: frame)
        registerForDraggedTypes(IncomingAttachments.draggedTypes)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    // Clicks and scrolling belong to the conversation underneath. AppKit finds
    // a drag destination by its registered types, not by hit testing.
    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    override func draggingEntered(_ sender: any NSDraggingInfo) -> NSDragOperation {
        guard IncomingAttachments.offersContent(sender.draggingPasteboard, includingPromises: true) else { return [] }
        onTargetChange?(true)
        return .copy
    }

    override func draggingUpdated(_ sender: any NSDraggingInfo) -> NSDragOperation {
        IncomingAttachments.offersContent(sender.draggingPasteboard, includingPromises: true) ? .copy : []
    }

    override func draggingExited(_ sender: (any NSDraggingInfo)?) { onTargetChange?(false) }

    override func draggingEnded(_ sender: any NSDraggingInfo) { onTargetChange?(false) }

    override func performDragOperation(_ sender: any NSDraggingInfo) -> Bool {
        receive(sender.draggingPasteboard)
    }

    /// The drop itself, separate from the drag session that delivers it.
    func receive(_ pasteboard: NSPasteboard) -> Bool {
        onTargetChange?(false)
        guard let content = IncomingAttachments.content(of: pasteboard, includingPromises: true),
              let deliver else { return false }
        IncomingAttachments.resolve(content, acceptance: acceptance, store: store, completion: deliver)
        return true
    }
}

private struct AttachmentDropTarget: NSViewRepresentable {
    let acceptance: IncomingAttachments.Acceptance
    let onTargetChange: (Bool) -> Void
    let deliver: (IncomingAttachmentDelivery) -> Void

    func makeNSView(context: Context) -> AttachmentDropView { AttachmentDropView() }

    func updateNSView(_ view: AttachmentDropView, context: Context) {
        view.acceptance = acceptance
        view.onTargetChange = onTargetChange
        view.deliver = deliver
    }

    static func dismantleNSView(_ view: AttachmentDropView, coordinator: ()) {
        view.onTargetChange = nil
        view.deliver = nil
    }
}

struct AttachmentDropHighlight: View {
    var body: some View {
        ZStack {
            // A neutral veil: the conversation window keeps its one colour
            // for the model at work.
            RoundedRectangle(cornerRadius: LLMiniUI.Radius.lg, style: .continuous)
                .fill(LLMiniUI.surfaceBase.opacity(0.82))
            RoundedRectangle(cornerRadius: LLMiniUI.Radius.lg, style: .continuous)
                .strokeBorder(LLMiniUI.outline, style: StrokeStyle(lineWidth: 2, dash: [8, 6]))
            Label("Drop to attach", systemImage: "paperclip")
                .font(LLMiniType.bodyStrong)
                .foregroundStyle(LLMiniUI.textPrimary)
                .padding(.horizontal, LLMiniUI.Space.xl)
                .padding(.vertical, LLMiniUI.Space.md)
                .background(LLMiniUI.surfaceRaised, in: Capsule())
        }
        .padding(LLMiniUI.Space.md)
        .accessibilityIdentifier("conversation.drop-highlight")
    }
}

private struct AttachmentDropTargetModifier: ViewModifier {
    let draft: ComposerDraft
    let acceptance: IncomingAttachments.Acceptance
    @State private var isTargeted = false

    func body(content: Content) -> some View {
        content.overlay {
            ZStack {
                if isTargeted { AttachmentDropHighlight() }
                AttachmentDropTarget(acceptance: acceptance,
                    onTargetChange: { isTargeted = $0 },
                    deliver: { draft.incomingAttachments.append($0) })
            }
            .allowsHitTesting(false)
        }
    }
}

extension View {
    /// Files and images dropped anywhere on this view go to the composer that owns `draft`.
    func attachmentDropTarget(draft: ComposerDraft, acceptance: IncomingAttachments.Acceptance) -> some View {
        modifier(AttachmentDropTargetModifier(draft: draft, acceptance: acceptance))
    }
}
