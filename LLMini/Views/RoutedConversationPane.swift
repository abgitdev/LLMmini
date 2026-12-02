import SwiftUI

/// Both single and split panes mount this same origin-bound wrapper.
struct RoutedConversationPane: View {
    let thread: ChatThread
    let fallbackController: ChatController
    let bottomDockHeight: CGFloat
    let agentBarLayout: AgentBarLayout
    @Environment(\.chatModelRouting) private var routing
    @Environment(ModelLibrary.self) private var library

    struct PresentationIdentity: Hashable {
        let chat: ChatRuntimeIdentity
        let laneID: UUID

        init(_ stamp: ChatModelRouteStamp) {
            chat = stamp.chat
            laneID = stamp.laneID
        }
    }

    var body: some View {
        if let routing {
            if thread.comparisonEnabledStorage == true || routing.presentationChoice(for: thread)?.use == .concurrentText {
                ComparisonConversationView(thread: thread, controller: routing.owners.primary.controller)
                    .environment(routing.owners.primary.runtime)
                    .id(thread.runtimeDescriptor.identity)
            } else if let stamp = routing.presentationRoute(for: thread, library: library),
               let lane = try? routing.lane(for: stamp) {
                ConversationView(thread: thread, controller: lane.controller,
                    bottomDockHeight: bottomDockHeight, agentBarLayout: agentBarLayout)
                    .environment(lane.runtime)
                    // Model choice updates the existing composer; replacing it dismisses its picker.
                    // A different chat or runtime lane still mounts its own presentation state.
                    .id(PresentationIdentity(stamp))
            } else {
                VStack(spacing: 12) {
                    Text("Choose a model for this conversation.")
                    ComposerModelControl(thread: thread, isGenerating: false)
                }
            }
        } else if thread.modelChoiceData != nil {
            Text("This conversation's saved model route is unavailable. Its messages and model choice are preserved.")
                .padding()
        } else {
            ConversationView(thread: thread, controller: fallbackController,
                bottomDockHeight: bottomDockHeight, agentBarLayout: agentBarLayout)
        }
    }
}

/// Task lifetime belongs to the app shell, not focus or selected split pane.
struct RoutedQueueMonitors: View {
    let routing: ChatModelRouting
    let library: ModelLibrary
    var body: some View {
        Color.clear.frame(width: 0, height: 0)
            .task {
                await routing.owners.primary.controller.monitorQueuedTurns(
                    threads: { routing.queuedThreads(for: .primary, library: library) },
                    availableModels: { library.models }, runtime: routing.owners.primary.runtime)
            }
            .task {
                await routing.owners.secondary.controller.monitorQueuedTurns(
                    threads: { routing.queuedThreads(for: .secondary, library: library) },
                    availableModels: { library.models }, runtime: routing.owners.secondary.runtime)
            }
            .task { await routing.owners.secondary.runtime.monitorModelIdleUnload() }
    }
}

struct RoutedApprovalSheetHost: View {
    let routing: ChatModelRouting
    let library: ModelLibrary
    @State private var visible: RoutedApproval?
    @State private var waitingForDismissal = false
    private var pendingIDs: [UUID?] {
        [routing.owners.primary.controller, routing.owners.secondary.controller].map { controller in
            controller.pendingApproval.flatMap { controller.offersFirstCommandChoice(for: $0) ? nil : $0.id }
        }
    }
    var body: some View {
        let presenting = visible
        Color.clear.frame(width: 0, height: 0)
            .sheet(item: Binding(get: { presenting }, set: { replacement in
                guard replacement == nil, let presenting, visible === presenting else { return }
                presenting.respond(approved: false)
                waitingForDismissal = true
                visible = nil
            }), onDismiss: {
                waitingForDismissal = false
                showNext()
            }) { origin in
                ApprovalSheet(request: origin.request, onResolve: { approved, allowAll in
                    origin.respond(approved: approved, allowAll: allowAll)
                }, onDecline: { instruction in
                    origin.decline(instruction: instruction)
                }, onPause: pauseAction(for: origin))
                .id(origin.request.id)
            }
            .onAppear { showNext() }
            .onChange(of: pendingIDs) {
                if let visible, !visible.isPending {
                    waitingForDismissal = true
                    self.visible = nil
                } else { showNext() }
            }
    }
    private func showNext() {
        guard visible == nil, !waitingForDismissal else { return }
        visible = routing.pendingApproval(library: library)
    }
    private func pauseAction(for origin: RoutedApproval) -> (@MainActor () async -> Bool)? {
        guard origin.canPause else { return nil }
        return { await origin.pause() }
    }
}
