import SwiftUI

// MARK: - Workspace columns

/// Widths of the columns right of the sidebar. They always add up to the
/// width the window gives them, so the conversation is never laid out wider
/// than what is visible.
struct WorkspaceColumnWidths: Equatable, Sendable {
    var chat: CGFloat
    var preview: CGFloat = 0
    var inspector: CGFloat = 0
}

enum WorkspaceColumnsPolicy {
    static let dividerWidth: CGFloat = 1

    /// `chatWidth` and `inspectorWidth` are what the user dragged to; without
    /// them the columns take the proportions the split had before.
    static func widths(total: CGFloat, showsPreview: Bool, showsInspector: Bool,
                       chatMinimum: CGFloat = ConversationPaneWidthPolicy.chatPaneMinimumWidth,
                       previewMinimum: CGFloat = ConversationPaneWidthPolicy.previewMinimumWidth,
                       inspectorMinimum: CGFloat, inspectorIdeal: CGFloat,
                       chatWidth: CGFloat? = nil, inspectorWidth: CGFloat? = nil) -> WorkspaceColumnWidths {
        let total = max(0, total)
        guard showsPreview || showsInspector else { return .init(chat: total) }
        let dividers = dividerWidth * ((showsPreview ? 1 : 0) + (showsInspector ? 1 : 0))
        let available = max(0, total - dividers)
        var inspector: CGFloat = 0
        if showsInspector {
            let reserved = chatMinimum + (showsPreview ? previewMinimum : 0)
            let preferred = inspectorWidth ?? (showsPreview ? total * 0.20 : inspectorIdeal)
            inspector = min(max(inspectorMinimum, preferred), max(inspectorMinimum, available - reserved))
            inspector = min(inspector, available)
        }
        let remaining = max(0, available - inspector)
        guard showsPreview else { return .init(chat: remaining, inspector: inspector) }
        let preferredChat = chatWidth ?? total * (showsInspector ? 0.42 : 0.58)
        let chat = min(max(chatMinimum, preferredChat), max(chatMinimum, remaining - previewMinimum))
        let boundedChat = min(chat, remaining)
        return .init(chat: boundedChat, preview: remaining - boundedChat, inspector: inspector)
    }
}

/// Which columns are present. A change returns them to their starting
/// proportions.
struct WorkspaceColumnsSignature: Equatable {
    let preview: Bool
    let inspectorMinimum: CGFloat
}

/// The line between two workspace columns. Dragging it resizes them.
struct WorkspaceColumnDivider: View {
    static let keyboardStep: CGFloat = 24
    let identifier: String
    /// The drag's horizontal distance from where it started.
    let onDrag: (CGFloat) -> Void
    let onEnd: () -> Void

    var body: some View {
        Rectangle().fill(LLMiniUI.line)
            .frame(width: WorkspaceColumnsPolicy.dividerWidth)
            .frame(maxHeight: .infinity)
            .overlay {
                Color.clear
                    .frame(width: 9)
                    .frame(maxHeight: .infinity)
                    .contentShape(Rectangle())
                    .pointerStyle(.columnResize)
                    .gesture(DragGesture(minimumDistance: 1, coordinateSpace: .global)
                        .onChanged { onDrag($0.translation.width) }
                        .onEnded { _ in onEnd() })
            }
            .zIndex(1)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(String(localized: "Resize columns"))
            .accessibilityAdjustableAction { direction in
                switch direction {
                case .increment: onDrag(Self.keyboardStep)
                case .decrement: onDrag(-Self.keyboardStep)
                @unknown default: return
                }
                onEnd()
            }
            .accessibilityIdentifier(identifier)
    }
}
