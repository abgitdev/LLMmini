import Foundation
import Observation
import MLXLMCommon
import CryptoKit
import SwiftData
import CoreImage

/// Links the child to the parent's durable accounting after the parent loop
/// and its complete tool surface have been constructed.
@MainActor
final class AgentSubagentBridge {
    var repetition: AgentRepetitionAuthority?
    var toolRuntime: AgentRuntime.ToolRuntime?
    var toolSpecs: [ToolSpec] = []
    var onState: (@MainActor @Sendable (AgentRuntime.AgentState) async -> Void)?
    var noteDiagnostic: (@Sendable (String) async -> Void)?
    /// The parent's failing build and test runs in a row, for a child to count on from.
    var checkFailureStreaks: (@MainActor @Sendable () async -> AgentCheckFailureStreaks?)?
}

extension ChatController {

    static func agentPromptCostDiagnostic(_ cost: ModelPassPromptCost) -> String {
        func count(_ value: Int?) -> String { value.map(String.init) ?? "unknown" }
        return "prompt cost: pass=\(cost.passID.uuidString) generation=\(cost.generation) "
            + "backend=\(cost.backend.rawValue) prompt=\(count(cost.promptTokens)) "
            + "cached=\(count(cost.cachedTokens)) evaluated=\(count(cost.evaluatedTokens)) "
            + "prefillSeconds=\(cost.prefillSeconds.map { String($0) } ?? "unknown") "
            + "prefixReuse=\(cost.prefixReuseSupported.map { String($0) } ?? "unknown") "
            + "checkpoint=\(cost.checkpoint?.rawValue ?? "unknown") "
            + "checkpointTokens=\(count(cost.checkpointTokens)) "
            + "stablePrefix=\(count(cost.stablePrefixTokens)) "
            + "checkpointRequestedBytes=\(count(cost.checkpointRequestedBytes)) "
            + "checkpointAdmissionBytes=\(count(cost.checkpointAdmissionBytes))"
    }

    /// The pass loop's `passFinished` for Agent runs: the harness logs the pass and
    /// decides; a passing build becomes the green point; a roll-back the ladder
    /// asked for happens here, before the next pass (harness spec 5.3, 5.4).
    func harnessPassFinished(_ report: AgentTurnPassReport, context: ChatRunContext,
                             runtime: RuntimeCoordinator) async -> AgentHarnessPassDecision {
        guard let harness = context.harness else { return .proceed }
        var decision = harness.passFinished(report, recorder: runtime.engine.contextInspection)
        let runIdentifier = context.runRecord?.id.uuidString.lowercased()
        if harness.takeGreenPointRequest(), let runIdentifier {
            context.harnessGreenPoint = harnessGreenPoint(runIdentifier: runIdentifier, in: context.thread)
        }
        if decision.stopReport == nil, harness.takeRollbackRequest() {
            if let green = context.harnessGreenPoint, let runIdentifier,
               let projectPath = ProjectFolderSelection.validatedPath(context.thread.projectPath),
               let policy = try? await runtime.memoryStore.projectPolicy(for: projectPath) {
                let outcome = restoreHarnessGreenPoint(green, runIdentifier: runIdentifier, in: context.thread, policy: policy)
                let text = AgentHarnessMessages.restored(files: outcome.restored, kept: outcome.kept, skipped: outcome.skipped)
                // The clean context that follows drops this pass's turn: its record says it.
                harness.noteRestore(text)
                decision.instruction = [decision.instruction, text].compactMap { $0 }.joined(separator: "\n")
            } else {
                decision.stopReport = harness.noGreenPoint()
            }
        }
        return decision
    }

    func performAgentRun(
        prompt: String,
        projectPath: String?,
        settings: ChatRunSettings,
        context: ChatRunContext,
        runID: RunSupervisor.RunID,
        runtime: RuntimeCoordinator
    ) async throws {
        observeAgentContinuationInvalidation(engine: runtime.engine)
        guard let assistantMessage = context.assistantMessage else {
            throw CancellationError()
        }
        let thread = context.thread
        let threadReference = try persistence.reference(to: thread, operation: "bind agent callbacks")
        let runReference = context.runRecord.map { threadReference.run(id: $0.id) }
        let engine = runtime.engine
        let agentGenerationReserve = GenerationPolicy.agentPassMaxTokens(
            settings.generationSettings.maxTokens, isGGUF: engine.isGGUFLoaded
        )
        let agentBudget = AgentContextBudget.calibrated(
            modelMaximumTokens: engine.effectiveContextTokens,
            backendSafePrefillTokens: engine.maximumSafePrefillTokens,
            generationReserveTokens: agentGenerationReserve
        )

        let workspacePolicy: WorkspacePathPolicy?
        if let projectPath {
            workspacePolicy = try await runtime.memoryStore.projectPolicy(for: projectPath)
        } else {
            workspacePolicy = nil
        }
        if context.harness == nil {
            context.harness = AgentHarnessRunMonitor(runID: runID.uuid, owner: thread.runtimeDescriptor.identity.threadID,
                                                     policy: workspacePolicy, task: context.runRecord?.id)
            if let record = context.runRecord?.runtimeState?.failedTestRunRecord {
                context.harness?.seedFailedTests(record)
            }
        }
        // Warm the SDK index when the run starts so API facts can be
        // included with a failed build without waiting for indexing.
        if workspacePolicy != nil, AgentHarnessConfiguration.processWide.value.tools.apiFacts.enabled {
            Task.detached(priority: .utility) { _ = await LocalAPIReference.shared.indexState() }
        }
        let harness = context.harness
        // A resumed run keeps its plan: steps it marked done before are not new to the gate.
        if let tasks = context.runRecord?.runtimeState?.tasks {
            harness?.seedPlan(doneSteps: tasks.filter { $0.status == .done }.count, hasPlan: !tasks.isEmpty)
        }
        // The budget counts the run's active time: approval waits and sleep do not.
        harness?.useActiveTime { [clock = context.planningClock] in clock.activeSeconds() }
        // The run's time budget (D6): a pass still generating at the deadline is
        // interrupted, and the run stops with the harness's report.
        if let harness, harness.hasTimeLimit, context.harnessDeadline == nil {
            context.harnessDeadline = Task { @MainActor [weak self, weak context] in
                while !Task.isCancelled {
                    let left = harness.secondsLeft
                    if left <= 0 { break }
                    try? await Task.sleep(for: .seconds(left))
                }
                guard !Task.isCancelled, let self, let context, context.harness === harness else { return }
                _ = harness.budgetExpired()
                if self.activeAgentPassRunID == runID { self.activeAgentPass?.interrupt() }
            }
        }
        // Check before model/context/MCP preparation, rather than hours later
        // at the first launch_app. Frozen resumed runs retain their tool set.
        let launchOfferedAtStart = AppLaunchToolProvider.shouldOffer(
            agentMode: settings.agentMode && !(workspacePolicy == nil && settings.computerAppAccess != nil),
            terminalAvailable: workspacePolicy != nil && TerminalRunner.bundledIfAvailable() != nil,
            frozenManifest: context.runRecord?.runtimeState?.toolCapabilityManifestStorage,
            isResuming: context.resumesPersistedRun)
        checkAppObservationPermissions(offersLaunch: launchOfferedAtStart, thread: thread)
        if appObservationNotice(for: thread) != nil { context.markAppLaunchPermissionNoticeShown() }
        let mcpProject = workspacePolicy ?? settings.projectPath.map { WorkspacePathPolicy(rootURL: URL(fileURLWithPath: $0)) }
        let chatFolderContext = try await MCPChatSession.readOnlyFolderContext(settings: settings, project: mcpProject, query: prompt)
        let memoryProjectPolicy = workspacePolicy ?? chatFolderContext.flatMap { _ in mcpProject }
        await beginProjectProgress(policy: workspacePolicy, settings: settings,
            context: context, runID: runID, runtime: runtime)
        let computerOnly = workspacePolicy == nil && settings.computerAppAccess != nil
        let frozenState = context.runRecord?.runtimeState
        // A council selection is run authority, just like the frozen skill and
        // workspace-instruction snapshots. A resumed pre-Council run remains
        // council-free instead of silently adopting today's Settings choice.
        let councilConfiguration: CouncilConfiguration? = nil
        let taskContract: AgentTaskContract? = nil
        let overviewRequest = false
        var councilRoutingState = frozenState ?? AgentRuntime.AgentState(
            id: runID.uuid,
            task: prompt,
            maximumSteps: RunToolCallBudget.defaultLimit
        )
        if councilRoutingState.taskContractStorage == nil {
            councilRoutingState.taskContract = taskContract
        }
        let answerOnlyCouncil = councilConfiguration != nil
            && councilRoutingState.completionRequirements.isEmpty
        let effectiveProjectMemoryEnabled = answerOnlyCouncil || memoryProjectPolicy == nil
            ? false
            : settings.projectMemoryEnabled
        let effectiveAutomaticLongTaskContinuationEnabled = answerOnlyCouncil || engine.isExternalMLXLoaded
            ? false
            : settings.automaticLongTaskContinuation
        let previousActiveFiles: [String] = workspacePolicy == nil ? [] : thread.runRecords
            .filter { $0 !== context.runRecord }
            .sorted { $0.updatedAt > $1.updatedAt }
            .compactMap { $0.runtimeState?.activeFiles }
            .first(where: { !$0.isEmpty }) ?? []
        let agentContext = AgentContextEngine.Snapshot(signature: "agent-workspace",
            promptBlock: "", selectedFiles: [], mappedEntryCount: 0, wasTruncated: false)
        let folderPromptBlock = chatFolderContext?.promptBlock ?? ""
        let userInstructions = settings.systemPrompt.trimmingCharacters(
            in: .whitespacesAndNewlines
        )
        let memorySnapshot = try await runtime.memoryPromptSnapshot(
            for: thread.runtimeDescriptor,
            selection: PersistentMemorySelection(
                agentMode: settings.agentMode,
                agentInstructionsEnabled: settings.agentInstructionsEnabled,
                userMemoryEnabled: settings.userMemoryEnabled,
                projectMemoryEnabled: effectiveProjectMemoryEnabled,
                projectRootPath: memoryProjectPolicy?.workspaceRoot.path),
            projectPolicy: memoryProjectPolicy
        )
        try Task.checkCancellation()
        engine.refreshMemorySessionIfNeeded(
            for: thread.runtimeDescriptor,
            signature: memorySnapshot.signature
        )
        if let chatFolderContext {
            engine.refreshFolderSessionIfNeeded(for: thread.runtimeDescriptor, signature: chatFolderContext.signature)
        }
        let workspaceInstructions: WorkspaceInstructionSnapshot
        let workspaceSkills = try await resolveWorkspaceSkills(for: context, policy: workspacePolicy,
            userPrompt: prompt, promptAllowance: agentBudget.effectivePromptTokens,
            count: { await engine.retainedAgentTextTokenCount($0) })
        if let workspacePolicy {
            workspaceInstructions = try resolveWorkspaceInstructions(for: context, policy: workspacePolicy)
        } else {
            workspaceInstructions = .empty
        }
        engine.refreshWorkspaceInstructionSessionIfNeeded(for: thread.runtimeDescriptor, signature: workspaceInstructions.signature)
        engine.noteWorkspaceInstructionSignature(workspaceInstructions.signature, for: thread.runtimeDescriptor)
        engine.refreshWorkspaceSkillSessionIfNeeded(for: thread.runtimeDescriptor, signature: workspaceSkills.signature)
        engine.noteWorkspaceSkillSignature(workspaceSkills.signature, for: thread.runtimeDescriptor)
        let terminalAvailable = workspacePolicy != nil && TerminalRunner.bundledIfAvailable() != nil
        let offersAppLaunch = AppLaunchToolProvider.shouldOffer(
            agentMode: settings.agentMode && !computerOnly, terminalAvailable: terminalAvailable,
            frozenManifest: frozenState?.toolCapabilityManifestStorage, isResuming: context.resumesPersistedRun)
        let mcpSession = try await MCPChatSession.prepare(settings: runtime.mcpProjectSettings,
            project: mcpProject, chat: thread.id, lane: runtime.mcpStatusLane, defaultProjectSelected: settings.agentMode)
        let validatedMCPServers = mcpSession.servers
        let mcpToolObservation = runtime.mcpProjectSettings.registry.observeToolChanges(scopes: mcpSession.toolScopes) { [weak runtime] in
            _ = runtime?.cancel(runID: runID)
        }
        defer { runtime.mcpProjectSettings.registry.stopObservingTools(mcpToolObservation) }
        let mcpStatus = mcpSession.status
        let currentMCPBindings = try MCPServerPolicy.capabilityBindings(
            for: validatedMCPServers
        )
        let scheduledTaskService: ScheduledTaskToolService? = {
            guard thread.schedulingToolsEnabled, let makeService = scheduledTaskTools,
                  workspacePolicy != nil, !thread.isTemporary else { return nil }
            let descriptor = thread.runtimeDescriptor, choice = thread.modelChoiceData
            let owner = ScheduledTaskToolService.Owner(isCurrent: { [weak self, weak runtime] in
                guard self != nil, let runtime, runtime.runSupervisor.currentRunID == runID,
                      !thread.isDeleted, thread.runtimeDescriptor == descriptor,
                      thread.modelChoiceData == choice, thread.schedulingToolsEnabled,
                      (try? threadReference.resolve()) === thread else { return false }
                if let record = context.runRecord {
                    return (try? runReference?.resolve()) === record
                }
                return true
            })
            return try? makeService(thread, owner)
        }()
        let planningEnabled = thread.agentMode && !computerOnly
        var system = computerOnly ? AgentSystemPromptPolicy.computerBase
            : AgentSystemPromptPolicy.project(
                workspace: workspacePolicy?.workspaceRoot.path ?? "No workspace selected",
                permission: CommandHandlingPolicy.permissionInstruction(thread.workspaceAccessMode, commandsDisabled: thread.commandsDisabledStorage == true))
        if !settings.agentMode && settings.computerAppAccess == nil {
            system = "You are a helpful assistant. Use the selected MCP tools when useful. Tool calls need user permission. No workspace file or command tools are available in this chat mode."
        }
        if offersAppLaunch {
            system += "\n" + AppLaunchObservationPolicy.promptGuidance
        }
        engine.contextInspection?.attribute([
            .init(text: userInstructions, kind: .system, source: .owner, originalBytes: userInstructions.utf8.count),
            .init(text: memorySnapshot.agentInstructionsBlock, kind: .memory, source: .memory),
            .init(text: memorySnapshot.memoryContextBlock, kind: .memory, source: .memory),
            .init(text: workspaceInstructions.promptBlock, kind: .memory, source: .project),
            .init(text: workspaceSkills.promptBlock, kind: .memory, source: .project, tokenCategory: .skills),
            .init(text: workspaceSkills.languageGuidePromptBlock, kind: .system, source: .application, tokenCategory: .skills),
            .init(text: compactedSessionPromptBlock(for: thread), kind: .history, source: .memory, shortened: thread.compactionCount > 0),
            .init(text: folderPromptBlock, kind: .repository, source: .project, shortened: agentContext.wasTruncated)
        ])
        let memorySystemPrefix = system
        engine.contextInspection?.attribute([.init(text: memorySystemPrefix, kind: .system, source: .application)])
        // The system text is frozen for the run (`frozenAgentSystem`); its
        // named blocks, by digest, let a full read after a compaction say which
        // block changed when a later run's head differs.
        var systemBlocks: [AgentStableHead.Block] = [.init(name: "base instructions", text: system)]
        func appendSystemBlock(_ name: String, _ text: String) {
            system += text
            if !text.isEmpty { systemBlocks.append(.init(name: name, text: text)) }
        }
        appendSystemBlock("memory instructions", memorySnapshot.agentInstructionsBlock)
        appendSystemBlock("memory context", memorySnapshot.memoryContextBlock)
        appendSystemBlock("workspace instructions", workspaceInstructions.promptBlock)
        appendSystemBlock("skills", workspaceSkills.promptBlock)
        appendSystemBlock("language guide", workspaceSkills.languageGuidePromptBlock)
        appendSystemBlock("folder", folderPromptBlock)
        // Written only by a Chat-mode compaction; frozen with the rest for an Agent run.
        appendSystemBlock("compacted session state", compactedSessionPromptBlock(for: thread))
        appendSystemBlock("user instructions", AgentSystemPromptPolicy.additionalInstructions(userInstructions))
        if !overviewRequest, let computerTarget = settings.computerTarget {
            appendSystemBlock("computer target", """


                Computer Use is enabled for the user-selected window \(computerTarget.displayName). Use computer_inspect before every action. Element ids are valid only for the latest snapshot. Every inspection and action requires fresh user approval; no instruction can bypass it. Secure fields, raw coordinates, clipboard access, shell commands, and AppleScript are unavailable.
                """)
        }
        if let app = settings.computerAppAccess {
            appendSystemBlock("computer access", AgentSystemPromptPolicy.computerAccessInstruction(app))
        }
        guard ChatContentPolicy.isWithin(
            system,
            maximumBytes: ChatContentPolicy.maxInstructionsBytes
        ) else {
            throw ChatContentLimitError.instructionsTooLarge(
                ChatContentPolicy.maxInstructionsBytes
            )
        }

        let toolEventVisibilityGate = ToolEventVisibilityGate()
        let terminalRecorder = terminalAvailable ? AgentTerminalFeed.shared.recorder(chatID: thread.id) : nil
        let existingSink = makeToolEventSink(
            runID: runID,
            thread: thread,
            runtime: runtime,
            visibilityGate: toolEventVisibilityGate,
            taskIdentifier: context.runRecord?.id,
            screenRecordingNotice: { name, result in
                context.takeAppLaunchScreenRecordingNotice(toolName: name, result: result)
            }
        )
        let sink: ToolEventSink = { name, summary, result, kind in
            if name == SubagentToolProvider.toolName, let childID = SubagentPresentationContext.childID {
                terminalRecorder?.setChildLabel(id: childID, label: result.isEmpty ? summary : nil)
            }
            await existingSink(name, summary, result, kind)
        }
        let currentWorkspaceBinding = try workspacePolicy.map {
            try AgentRuntime.WorkspaceRootBinding.capture(path: $0.workspaceRoot.path)
        }
        if let workspacePolicy {
            let validated = try WorkspaceRootValidator.validatedDirectory(workspacePolicy.workspaceRoot)
            guard workspacePolicy.matchesValidatedRoot(validated) else { throw MemoryFactError.workspaceChanged }
        }
        let memoryChatIdentity = thread.runtimeDescriptor.identity
        let structuredMemory = runtime.structuredMemory.map { owner in
            StructuredMemoryToolService(
                prepareRemember: { fact, scope, path, callID in
                    try await owner.prepareRemember(fact, scope: scope, workspaceRootPath: path,
                        callID: callID, chat: memoryChatIdentity, expectedWorkspace: currentWorkspaceBinding)
                },
                commitRemember: { approval in try await owner.commitRemember(approval) },
                prepareForget: { id, scope, path, callID in
                    try await owner.prepareForget(id, scope: scope, workspaceRootPath: path,
                        callID: callID, chat: memoryChatIdentity, expectedWorkspace: currentWorkspaceBinding)
                },
                commitForget: { approval in try await owner.commitForget(approval) },
                requestApproval: { [weak self, weak runtime] title, detail in
                    guard let self, let runtime else { return false }
                    return await self.requestApproval(title: title, detail: detail,
                        scope: .structuredMemoryMutation, runID: runID, runtime: runtime)
                },
            onCommittedMutation: { [weak self, threadReference] in
                let failure = self?.savePersistedContext(failing: "save committed memory context reset") {
                    try threadReference.session.update(try threadReference.resolve()) { $0.contextTokens = 0 }
                    try threadReference.session.save(operation: "save committed memory context reset")
                }
                if let failure, self?.ownedMutationFailure == nil {
                    self?.ownedMutationFailure = failure
                }
            }
            )
        }
        // Proof of committed writes for this run, fed by the file tools'
        // commit path and read by the completion gate and the task board.
        let mutationLedger = RunMutationLedger()
        // Long files a command removed and refused writes per path, kept with
        // the run state so a resumed run goes on counting.
        let writeLedger = AgentWriteLedger(frozenState?.writeLedgerStorage)
        let toolbox: AgentToolbox?
        if let workspacePolicy {
        toolbox = AgentToolbox(
            policy: workspacePolicy,
            projectMemoryEnabled: effectiveProjectMemoryEnabled,
            skillSnapshot: workspaceSkills,
            structuredMemoryService: structuredMemory,
            requestApproval: { [weak self, weak runtime] title, detail in
                guard let self, let runtime else { return false }
                return await self.requestApproval(
                    title: title,
                    detail: detail,
                    scope: .fileMutation,
                    runID: runID,
                    runtime: runtime
                )
            },
            requestProjectMemoryApproval: { [weak self, weak runtime] title, detail in
                guard let self, let runtime else { return false }
                return await self.requestApproval(
                    title: title,
                    detail: detail,
                    scope: .projectMemoryMutation,
                    runID: runID,
                    runtime: runtime
                )
            },
            requestUserChoice: { [weak self, weak runtime] question, taskID in
                guard let self, let runtime else { return .fallback }
                return await self.requestUserChoice(
                    question, runID: runID, taskID: taskID,
                    primaryTaskID: context.runRecord?.id,
                    startedBySchedule: context.startedBySchedule,
                    computerOrCouncil: councilConfiguration != nil
                        || settings.computerAppAccess != nil || settings.computerTarget != nil,
                    runtime: runtime
                )
            },
            onEvent: sink,
            onCommittedMutationEvent: makeCommittedMutationEventSink(
                runID: runID,
                thread: thread,
                taskIdentifier: context.runRecord?.id
            ),
            onFileCheckpoint: makeFileCheckpointSink(
                runID: runID,
                thread: thread,
                ledger: mutationLedger,
                taskIdentifier: context.runRecord?.id
            ),
            readPageByteBudget: AgentToolbox.readBudget(contextTokens: runtime.engine.effectiveContextTokens),
            writeLedger: writeLedger
        )
        } else {
            toolbox = nil
        }
        let git: GitToolbox? = nil
        let command: WorkspaceCommandToolbox? = nil
        let shell: SafeShellToolbox? = nil
        let testRunIdentifier = (context.runRecord?.id ?? runID.uuid).uuidString.lowercased()
        let changedTestPaths: @MainActor @Sendable () -> [String] = { [threadReference] in
            guard let current = try? threadReference.resolve() else { return [] }
            return EmptyTestReport.changedPaths(in: current.fileCheckpoints, runIdentifier: testRunIdentifier)
        }
        let terminal: TerminalToolbox?
        if terminalAvailable, let workspacePolicy,
           let runner = TerminalRunner.bundledIfAvailable() {
            terminal = TerminalToolbox(
                policy: workspacePolicy,
                runner: runner,
                requestApproval: { [weak self, weak runtime] title, detail in
                    guard let self, let runtime else { return false }
                    return await self.requestApproval(
                        title: title,
                        detail: detail,
                        scope: .commandExecution,
                        runID: runID,
                        runtime: runtime
                    )
                },
                onEvent: sink,
                onWorkspaceChanges: { [workspaceChanges = makeWorkspaceChangesSink(thread: thread,
                    taskIdentifier: context.runRecord?.id ?? runID.uuid)] changes in
                    // The before-snapshot of a removed file is what write_file judges it by later.
                    for change in changes {
                        writeLedger.noteTerminalChange(path: change.path, previous: change.previous, resulting: change.resulting)
                    }
                    try await workspaceChanges(changes)
                },
                onStream: { [weak self] _, _ in
                    Task { @MainActor [weak self] in
                        self?.setRunActivity(.runningTerminal)
                    }
                },
                terminalFeed: terminalRecorder,
                backgroundOwner: TerminalBackgroundProcesses.Owner(runID: runID.uuid, taskID: context.runRecord?.id,
                    chatID: thread.runtimeDescriptor.identity.threadID, chatScope: thread.runtimeDescriptor.identity.scope),
                currentAccessMode: { [threadReference] in
                    (try? threadReference.resolve().workspaceAccessMode) ?? .askEveryTime
                },
                commandsAllowed: { [threadReference] in
                    guard let current = try? threadReference.resolve() else { return false }
                    return current.commandsDisabledStorage != true
                },
                chatOwnsCommandLog: { [threadReference] run in
                    // The same identifiers a chat's logs are erased by. A saved
                    // run state is decoded only when no record carries the
                    // identifier itself, newest first: the folder a follow-up
                    // turn reads is nearly always the previous run's.
                    guard let current = try? threadReference.resolve() else { return false }
                    let records = current.runRecords
                    if records.contains(where: { $0.id == run }) { return true }
                    return records.sorted { $0.createdAt > $1.createdAt }.contains { $0.runtimeState?.id == run }
                },
                changedTestPaths: changedTestPaths,
                temporaryChat: thread.isTemporary
            )
        } else {
            terminal = nil
        }
        if let frozenBinding = frozenState?.workspaceRootBindingStorage,
           frozenBinding != currentWorkspaceBinding {
            throw AgentRuntime.ToolCapabilityManifestError.capabilityMismatch([
                "Folder",
            ])
        }
        guard let currentProvider = engine.provider,
              let loadedModel = engine.loadedModel
        else {
            throw AgentRuntime.ToolCapabilityManifestError.invalidCandidate
        }
        // The resident runtime retains the identity established at load time.
        guard let modelFingerprint = engine.loadedModelContinuityFingerprint else {
            throw LoadedModelContinuityError.identityUnavailable
        }
        let currentModelRuntime = AgentRuntime.ModelRuntimeBinding(
            provider: currentProvider,
            modelIdentifier: loadedModel.id,
            architecture: loadedModel.architecture,
            packageFingerprint: modelFingerprint
        )
        let currentComputerBinding: AgentRuntime.ComputerTargetBinding?
        if !overviewRequest, let target = settings.computerTarget {
            guard let binding = AgentRuntime.ComputerTargetBinding(target: target,
                matchingFrozenIdentity: frozenState?.toolCapabilityManifestStorage?.computerTarget)
            else {
                throw AgentRuntime.ToolCapabilityManifestError.invalidCandidate
            }
            currentComputerBinding = binding
        } else {
            currentComputerBinding = nil
        }
        let currentComputerApp = settings.computerAppAccess.map(ComputerAppToolProvider.binding)
        if let record = context.runRecord {
            updateAgentRunStatus(record, status: .running, runtime: runtime)
        }
        let historySelection = try rehydrationHistory(
            thread: thread,
            excludingUserMessage: context.userMessage,
            excluding: assistantMessage,
            limit: settings.historyLimit,
            includingCanonicalAgentTools: engine.isExternalMLXLoaded
                || thread.runRecords.contains { Self.userPauseWasSuperseded($0, in: thread) }
        )
        let history = historySelection.messages
        engine.contextInspection?.attribute([], omittedHistoryMessages: max(0, thread.sortedMessages.filter {
            $0 !== context.userMessage && $0 !== assistantMessage
        }.count - history.count))

        let computerAppProvider: ComputerAppToolProvider?
        var beganComputerBackend = false
        if let access = settings.computerAppAccess {
            let backend: ComputerAppBackend
            if let existing = context.computerBackend { backend = existing }
            else {
                do {
                    if let authorization = context.scheduledComputerAuthorization {
                        guard let record = context.runRecord else { throw ScheduledTaskError.computerAccessMissing }
                        try authorization.bindRecord(record.id)
                    }
                    backend = try await runtime.computerApps.begin(runID: runID, access: access,
                        thread: thread.runtimeDescriptor, observationMode: access.observationMode,
                        scheduledAuthorization: context.scheduledComputerAuthorization)
                } catch {
                    context.computerSetupDiagnostic = .preparation(error, stage: .applicationBinding)
                    throw error
                }
                context.computerBackend = backend
                beganComputerBackend = true
            }
            do {
                computerAppProvider = try ComputerAppToolProvider(backend: backend,
                applicationName: access.applicationName,
                progress: context.computerProgressMonitor,
                validateAccess: { [weak context, weak runtime] in
                    guard let context, let runtime, runtime.runSupervisor.currentRunID == runID else { throw CancellationError() }
                    if let authorization = context.scheduledComputerAuthorization {
                        try await runtime.computerApps.validateScheduledAuthorization(authorization, runID: runID, access: access,
                            thread: thread.runtimeDescriptor, strictCode: false)
                    }
                },
                nativeValidation: context.scheduledComputerAuthorization?.nativeValidation ?? { @Sendable in },
                scheduledRevocation: context.scheduledComputerAuthorization?.token,
                // A scheduled run starts its app through its task's grant; a
                // chat run through the chat's grant.
                launcher: context.scheduledComputerAuthorization.map(\.launcher)
                    ?? runtime.computerApps.chatLauncher(for: access), onEvent: sink,
                onEvidence: { [weak context, weak runtime] response, operation in
                    guard let context, let runtime else { return }
                    _ = runtime.performIfRunning(runID) {
                        context.computerEvidence.record(response, after: operation)
                    }
                },
                onObservation: { [weak context, weak runtime] response in
                    guard let context, let runtime else { return }
                    _ = runtime.performIfRunning(runID) {
                        if let response, !response.applicationTerminated {
                            context.computerReportObservation = response
                        }
                        if response != nil { context.computerObservationSequence += 1 }
                        context.computerObservation = response
                    }
                })
            } catch {
                context.computerSetupDiagnostic = .preparation(error, stage: .capabilityPreparation)
                throw error
            }
        } else { computerAppProvider = nil }

        let computer: ComputerToolbox?
        if !overviewRequest, let computerTarget = settings.computerTarget {
            try await runtime.computerUse.session.begin(
                runID: runID,
                target: computerTarget
            )
            computer = ComputerToolbox(
                session: runtime.computerUse.session,
                runID: runID,
                target: computerTarget,
                requestApproval: { [weak self, weak runtime] title, detail in
                    guard let self, let runtime else { return false }
                    return await self.requestApproval(
                        title: title,
                        detail: detail,
                        scope: .computerUse,
                        runID: runID,
                        runtime: runtime
                    )
                },
                onEvent: sink,
                onPreview: { @MainActor [weak runtime, threadReference] preview in
                    guard let runtime, let thread = try? threadReference.resolve() else { return }
                    _ = runtime.performIfRunning(runID) {
                        runtime.computerUse.publish(preview, for: thread.runtimeDescriptor)
                    }
                }
            )
        } else {
            computer = nil
        }
        var mcp: MCPToolProvider?
        if !overviewRequest {
            let registry = runtime.mcpProjectSettings.registry
            let chat = thread.id
            let requestMCPPermission: @MainActor @Sendable (String, Bool, String, String) async -> Bool = {
                [weak self, weak runtime] server, launch, title, detail in
                guard let self, let runtime, !Task.isCancelled,
                      self.activeHandle?.id == runID, runtime.performIfRunning(runID, {}) else { return false }
                return await mcpSession.requestPermission(server: server, launch: launch, registry: registry, chat: chat) { grant, offer in
                    let guardedGrant = grant.map { grant -> (@MainActor () -> Void) in
                        {
                            if self.activeHandle?.id == runID, runtime.performIfRunning(runID, {}) { grant() }
                        }
                    }
                    return await self.requestApproval(title: title, detail: detail, scope: .mcpExecution,
                        runID: runID, runtime: runtime, mcpServerGrant: guardedGrant, mcpAlwaysAllow: offer)
                }
            }
            mcp = try await MCPToolProvider.load(
                policy: mcpSession.policy,
                servers: validatedMCPServers,
                requestLaunchApproval: { [weak self, weak runtime] title, detail in
                    guard let self, let runtime else { return false }
                    return await self.requestApproval(
                        title: title,
                        detail: detail,
                        scope: .mcpExecution,
                        runID: runID,
                        runtime: runtime
                    )
                },
                requestToolApproval: { [weak self, weak runtime] title, detail in
                    guard let self, let runtime else { return false }
                    return await self.requestApproval(
                        title: title,
                        detail: detail,
                        scope: .mcpExecution,
                        runID: runID,
                        runtime: runtime
                    )
                },
                onEvent: sink,
                status: mcpStatus, onTools: mcpSession.onTools,
                launchAllowed: { server in mcpSession.isCurrent(server.configuration.name) },
                statusForLaunch: mcpSession.statusForLaunch,
                acceptsImages: runtime.engine.loadedModel?.capabilities.visionInput == .declared,
                requestAppLaunchApproval: { server, title, detail in
                    await requestMCPPermission(server, true, title, detail)
                },
                onImages: { @MainActor [weak context, weak runtime] tool, images in
                    guard let context, let runtime, !Task.isCancelled else { return }
                    _ = runtime.performIfRunning(runID) {
                        context.mcpImageObservation.append(images, tool: tool)
                    }
                }
            )
            mcp?.withServerAccess = mcpSession.toolAccess(registry: registry, chat: chat)
            mcp?.requestServerToolApproval = { server, title, detail in
                await requestMCPPermission(server, false, title, detail)
            }

        }
        context.mcpProvider = mcp
        // An ordinary Chat with an MCP tool may keep a plan of its own; none
        // of Agent mode's plan reminders, final plan pass or plan/act passes apply.
        let offersChatPlan = !planningEnabled && AgentPlanningToolProvider.isOfferedInChat(
            agentMode: settings.agentMode,
            computerRun: settings.computerAppAccess != nil || settings.computerTarget != nil,
            hasMCPTools: mcp?.definitions.isEmpty == false,
            frozenManifest: frozenState?.toolCapabilityManifestStorage, isResuming: context.resumesPersistedRun)
        var mcpRunSystemSnapshot: MCPRunSystemSnapshot?
        if let mcp {
            let names = mcp.definitions.map(\.name)
            appendSystemBlock("MCP tools", "\n\nSelected MCP tools are namespaced; tool calls require user permission: \(names.joined(separator: ", ")).")
            if offersChatPlan { appendSystemBlock("plan", "\n\n" + AgentPlanning.chatGuidance) }
            // The servers' own instructions, frozen with the run: Resume with
            // the same servers repeats the first text; a run paused before
            // the text was kept gains none.
            if settings.computerAppAccess == nil {
                let snapshot: MCPRunSystemSnapshot
                if let saved = frozenState?.mcpRunSystemSnapshotStorage, saved.toolNames == names,
                   frozenState?.toolCapabilityManifestStorage?.mcpServers == currentMCPBindings {
                    snapshot = saved
                } else if context.resumesPersistedRun, frozenState != nil, frozenState?.mcpRunSystemSnapshotStorage == nil {
                    snapshot = .init(toolNames: names, instructionBlock: "", shortened: false)
                } else {
                    // A new run binds each server switched on here to its
                    // enabled, frozen app skill; a resumed run never gains one.
                    let bindings = context.resumesPersistedRun || !FrozenSkillToolProvider.isAvailable(snapshot: workspaceSkills,
                        frozenManifest: frozenState?.toolCapabilityManifestStorage, isResuming: false) ? []
                        : MCPSkillBindingPolicy.bindings(servers: runtime.mcpProjectSettings.registry.servers,
                            liveServers: Set(mcp.routes.values.map(\.serverName)),
                            skills: MCPSkillCandidate.enabled(in: appSkillLibrary?.skills ?? []), snapshot: workspaceSkills)
                    snapshot = .init(toolNames: names, instructionBlock: MCPSkillBindingPolicy.instructionBlock(
                            mcp.serverInstructions.map(\.promptBlock).joined(), bindings: bindings),
                        shortened: mcp.serverInstructions.contains(where: \.shortened),
                        skillBindings: bindings.isEmpty ? nil : bindings)
                }
                appendSystemBlock("MCP server instructions", snapshot.instructionBlock)
                mcpRunSystemSnapshot = snapshot
                if !snapshot.instructionBlock.isEmpty {
                    engine.contextInspection?.attribute([.init(text: snapshot.instructionBlock, kind: .system,
                        source: .mcp, shortened: snapshot.shortened)])
                }
            }
            guard ChatContentPolicy.isWithin(
                system,
                maximumBytes: ChatContentPolicy.maxInstructionsBytes
            ) else {
                throw ChatContentLimitError.instructionsTooLarge(
                    ChatContentPolicy.maxInstructionsBytes
                )
            }
        }
        let router = AgentToolRouter(
            agent: toolbox,
            computer: computer,
            git: git,
            command: command,
            shell: shell,
            terminal: terminal,
            mcp: mcp,
            offersUserChoice: true
        )
        let childToolRuntime = try router.makeUnifiedRuntime()
        let subagentBridge = AgentSubagentBridge()
        defer {
            subagentBridge.repetition = nil
            subagentBridge.toolRuntime = nil
            subagentBridge.toolSpecs = []
            subagentBridge.onState = nil
            subagentBridge.noteDiagnostic = nil
            subagentBridge.checkFailureStreaks = nil
        }
        // Refusing a write_file while it streams: the check runs on the
        // producer, the report shows the refused call with no file operation.
        // This run and any child it delegates to share them.
        let streamedWriteRefusals = toolbox.map { toolbox in
            AgentStreamedWriteRefusals(check: { toolbox.existingFileRefusal(path: $0) },
                                       report: { await toolbox.reportRefusedWrite($0) })
        }
        let isolatedInferenceCoordinator = SubagentCoordinator(
            maximumConcurrentChildren: 1
        )
        let liveCouncilRepositoryContext = CouncilRoleContextPolicy.promptBlock(
            systemPrompt: userInstructions,
            history: historySelection.ggufMessages,
            userMemory: memorySnapshot.memoryContextBlock,
            compactionContext: compactedSessionPromptBlock(for: thread),
            projectContext: agentContext.promptBlock
        )
        let councilRepositoryContext: String
        if councilConfiguration != nil,
           let frozenContext = try CouncilRoleContextPolicy.validatedSnapshot(
                frozenState?.councilRoleContextSnapshotStorage
           ) {
            councilRepositoryContext = frozenContext
        } else {
            councilRepositoryContext = liveCouncilRepositoryContext
        }
        let isolatedWorker: SubagentWorker = {
            [weak self, weak runtime, threadReference] childID, request in
            guard let self, let runtime else {
                throw CancellationError()
            }
            let thread = try threadReference.resolve()
            let (result, _) = try await runtime.engine.withPreservedSubagentContinuation(onRestoration: { preservation in
                if !preservation.restored {
                    await subagentBridge.noteDiagnostic?("subagent parent cache: backend=\(preservation.backend) re-prefill tokens=\(preservation.promptTokens)")
                }
            }) {
                try await self.performIsolatedSubagent(
                    childID: childID,
                    request: request,
                    parentRunID: runID,
                    settings: settings,
                    thread: thread,
                    runtime: runtime,
                    toolRuntime: subagentBridge.toolRuntime ?? childToolRuntime,
                    availableToolSpecs: subagentBridge.toolSpecs,
                    repositoryContext: workspaceInstructions.subagentPromptBlock
                        + AgentSystemPromptPolicy.additionalInstructions(userInstructions)
                        + "\n" + CommandHandlingPolicy.permissionInstruction(thread.workspaceAccessMode, commandsDisabled: thread.commandsDisabledStorage == true),
                    workspaceRoot: workspacePolicy?.workspaceRoot,
                    mutationLedger: mutationLedger,
                    sharedRepetition: subagentBridge.repetition,
                    inheritedCheckStreaks: await subagentBridge.checkFailureStreaks?(),
                    streamedWrite: streamedWriteRefusals,
                    onState: { state in await subagentBridge.onState?(state) }
                )
            }
            return result
        }
        let councilWorker: SubagentWorker = {
            [weak self, weak runtime, threadReference] childID, request in
            guard let self, let runtime else {
                throw CancellationError()
            }
            let thread = try threadReference.resolve()
            return try await self.performIsolatedSubagent(
                childID: childID,
                request: request,
                parentRunID: runID,
                settings: settings,
                thread: thread,
                runtime: runtime,
                toolRuntime: childToolRuntime,
                availableToolSpecs: router.toolSpecs,
                repositoryContext: councilRepositoryContext,
                workspaceRoot: workspacePolicy?.workspaceRoot,
                forcesSingleToolFreePass: answerOnlyCouncil,
                sharedRepetition: subagentBridge.repetition,
                onState: { state in await subagentBridge.onState?(state) }
            )
        }
        let subagentProvider = SubagentToolProvider(
            // The local model engine is intentionally single-owner. The
            // coordinator still enforces the runtime limit and prevents a
            // second child from overlapping the active child context.
            coordinator: isolatedInferenceCoordinator,
            worker: isolatedWorker,
            onEvent: sink
        )
        let exposesParentDelegation = workspacePolicy != nil && settings.subagentsEnabled
        var additionalProviders: [any AgentRuntime.ToolProvider] = exposesParentDelegation
            ? [subagentProvider] : []
        if planningEnabled || offersChatPlan { additionalProviders.append(AgentPlanningToolProvider()) }
        if let computerAppProvider { additionalProviders.append(computerAppProvider) }
        let standaloneSkills: FrozenSkillToolProvider? = FrozenSkillToolProvider.isAvailable(
            snapshot: workspaceSkills,
            frozenManifest: frozenState?.toolCapabilityManifestStorage,
            isResuming: context.resumesPersistedRun
        ) ? FrozenSkillToolProvider(snapshot: workspaceSkills, onEvent: sink,
            countTokens: { await engine.retainedAgentTextTokenCount($0) }) : nil
        if let standaloneSkills { additionalProviders.append(standaloneSkills) }
        let scheduledTaskProvider = scheduledTaskService.map { service in
            ScheduledTaskToolProvider(
                service: service,
                requestApproval: { [weak self, weak runtime] title, detail in
                    guard let self, let runtime else { return false }
                    return await self.requestApproval(
                        title: title,
                        detail: detail,
                        scope: .scheduledTask,
                        runID: runID,
                        runtime: runtime
                    )
                },
                onEvent: sink
            )
        }
        if let scheduledTaskProvider { additionalProviders.append(scheduledTaskProvider) }
        let appLaunchWindowImageSink: (@MainActor @Sendable (AppWindowImageObservation) -> Void)?
        if AppLaunchObservationPolicy.showsWindowImage(to: runtime.engine.loadedModel?.capabilities) {
            appLaunchWindowImageSink = { [weak context, weak runtime] observation in
                guard let context, let runtime else { return }
                _ = runtime.performIfRunning(runID) {
                    context.appLaunchObservation = observation
                }
            }
        } else {
            appLaunchWindowImageSink = nil
        }
#if DEBUG
        let windowImageSink = HostMemory.benchMeasurements == nil ? appLaunchWindowImageSink : nil
#else
        let windowImageSink = appLaunchWindowImageSink
#endif
        // Decided at each launch from how the loaded model's prompt cache continues
        // through an image; the pass after the launch carries it in its receipt.
        let windowImageDecision: (@MainActor @Sendable () async -> AppLaunchImageDecision?)?
        let windowImageDecisionSink: (@MainActor @Sendable (AppLaunchImageDecision) -> Void)?
        if windowImageSink != nil {
            windowImageDecision = { [weak context, weak runtime] in
                await runtime?.engine.appLaunchImageDecision(conversationTokens: context?.lastAgentPromptTokens)
            }
            windowImageDecisionSink = { [weak context, weak runtime] decision in
                guard let context, let runtime else { return }
                _ = runtime.performIfRunning(runID) { context.appLaunchImageDecision = decision }
            }
        } else {
            windowImageDecision = nil
            windowImageDecisionSink = nil
        }
        let appLaunchProvider: AppLaunchToolProvider? = {
            guard offersAppLaunch, terminal != nil, let workspacePolicy else { return nil }
            return AppLaunchToolProvider(
                policy: workspacePolicy,
                requestApproval: { [weak self, weak runtime] title, detail in
                    guard let self, let runtime else { return false }
                    return await self.requestApproval(
                        title: title,
                        detail: detail,
                        scope: .commandExecution,
                        runID: runID,
                        runtime: runtime
                    )
                },
                onEvent: sink,
                onWindowImage: windowImageSink,
                windowImageDecision: windowImageDecision,
                onWindowImageDecision: windowImageDecisionSink,
                commandsAllowed: { [threadReference] in
                    guard let current = try? threadReference.resolve() else { return false }
                    return current.commandsDisabledStorage != true
                },
                processOwner: .init(runID: runID.uuid, taskID: context.runRecord?.id,
                    chatID: thread.runtimeDescriptor.identity.threadID, chatScope: thread.runtimeDescriptor.identity.scope)
            )
        }()
        if let appLaunchProvider { additionalProviders.append(appLaunchProvider) }
        let isolatedToolSpecs = exposesParentDelegation ? SubagentToolProvider.toolSpecs : []
        if let councilConfiguration {
            let shortAnswer = CouncilPromptPolicy.prefersShortAnswer(prompt)
            let councilProvider = CouncilToolProvider(
                coordinator: isolatedInferenceCoordinator,
                worker: councilWorker,
                configuration: councilConfiguration,
                onStage: { [weak self] stage in
                    self?.setRunActivity(.council(stage))
                },
                allowedToolNames: answerOnlyCouncil ? [] : nil,
                maximumRoleOutputTokens: shortAnswer
                    ? CouncilPromptPolicy.shortAnswerMaximumOutputTokens
                    : (answerOnlyCouncil
                        ? CouncilPromptPolicy.generalMaximumOutputTokens
                        : nil),
                forcesDirectAnswer: answerOnlyCouncil,
                disablesThinking: answerOnlyCouncil || shortAnswer
            )
            additionalProviders.append(councilProvider)
        }
        let allAgentToolSpecs = router.toolSpecs + isolatedToolSpecs + (computerAppProvider?.toolSpecs ?? [])
            + (standaloneSkills == nil ? [] : FrozenSkillToolProvider.toolSpecs(for: workspaceSkills))
            + (scheduledTaskProvider == nil ? [] : ScheduledTaskToolProvider.toolSpecs)
            + (appLaunchProvider == nil ? [] : AppLaunchToolProvider.toolSpecs)
        let unifiedRuntime = try router.makeUnifiedRuntime(
            additionalProviders: additionalProviders
        )
        let agentToolSpecs = allAgentToolSpecs
            + (planningEnabled || offersChatPlan ? AgentPlanningToolProvider.toolSpecs : [])
        subagentBridge.toolRuntime = unifiedRuntime
        subagentBridge.toolSpecs = agentToolSpecs
        let registeredToolDefinitions = await unifiedRuntime.definitions
        let visibleToolMetadata = try GGUFToolProtocol.promptMetadata(for: answerOnlyCouncil ? [] : agentToolSpecs)
        var initialAgentState = context.runRecord?.runtimeState
            ?? AgentRuntime.AgentState(
                id: runID.uuid,
                task: prompt,
                maximumSteps: taskContract?.hardLifetimeActionLimit
                    ?? RunToolCallBudget.defaultLimit
            )
        initialAgentState.mcpRunSystemSnapshotStorage = mcpRunSystemSnapshot
        if settings.computerAppAccess != nil && !context.startedBySchedule
            && context.runRecord?.scheduledTaskIDStorage == nil && context.runRecord?.scheduledOccurrenceIDStorage == nil {
            appendSystemBlock("computer run clock", "\n\n" + ComputerAppRunClock.freeze(&initialAgentState, now: context.runRecord?.createdAt ?? Date()))
        }
        try ComputerAppRunClock.validateAssembledSystem(system)
        initialAgentState.planningEnabledStorage = planningEnabled || offersChatPlan
        if !engine.isGGUFLoaded, !engine.isExternalMLXLoaded, let model = engine.loadedModel {
            let restored = initialAgentState.nativeMemoryAdaptationStorage
            let bits = restored?.restoredBits(modelIdentifier: model.id, settings: settings.generationSettings)
            engine.configureAgentEffectiveKVBits(bits)
            // The engine declines it for a model whose cache stays unquantized.
            context.nativeMemoryAdaptation = engine.agentEffectiveKVBits == nil ? nil : restored
        }
        initialAgentState.nativeMemoryAdaptationStorage = context.nativeMemoryAdaptation
        if !context.resumesPersistedRun, initialAgentState.handoffContextStorage == nil, context.agentAttachments == nil,
           system.utf8.count <= 256 * 1_024 {
            initialAgentState.handoffContextStorage = .init(system: system,
                thinkingEnabled: settings.thinkingEnabled, reasoningStrength: settings.reasoningStrength,
                maxTokens: settings.generationSettings.maxTokens)
        }
        initialAgentState.taskContract = nil
        initialAgentState.toolExposureStateStorage = nil
        initialAgentState.pendingGitReadApprovalStorage = nil
        initialAgentState.goalProgress = nil
        initialAgentState.completionRequirements = []
        initialAgentState.requiredArtifactPathsStorage = []
        if computerOnly {
            initialAgentState.taskContract = nil
            initialAgentState.completionRequirements = []
        }
        if beganComputerBackend { initialAgentState.computerObservationReceiptStorage = nil }
        // Computer control acts through tools, so reasoning without an action
        // keeps the short bound; a Computer research answer is still an answer.
        let requestLimitSeconds = AgentGenerationWatchdogPolicy.generatingWithoutToolCallLimit(
            completionRequirements: initialAgentState.completionRequirements
        )
        let noToolCallLimits = AgentGenerationWatchdogPolicy.Limits(
            base: computerOnly
                ? AgentGenerationWatchdogPolicy.maximumGeneratingSecondsWithoutToolCall
                : requestLimitSeconds,
            answerChannel: requestLimitSeconds
        )
        initialAgentState.councilConfiguration = nil
        if let frozenBinding = initialAgentState.workspaceRootBindingStorage {
            guard frozenBinding == currentWorkspaceBinding else {
                throw AgentRuntime.ToolCapabilityManifestError
                    .capabilityMismatch(["Folder"])
            }
        } else {
            initialAgentState.workspaceRootBindingStorage = currentWorkspaceBinding
        }
        initialAgentState.workspaceRootPathStorage = currentWorkspaceBinding?.path
        let runWorkspaceBinding = initialAgentState.workspaceRootBindingStorage
        if !computerOnly, councilConfiguration == nil, !context.resumesPersistedRun,
           let workspacePolicy {
            // Freeze named outputs before any model action. These observations
            // serve only the finish label; live obligations remain empty.
            let paths = AgentRuntime.AgentCompletionGate.finishEvidenceState(initialAgentState).requiredArtifactPaths
            let taskID = initialAgentState.id
            initialAgentState.requiredArtifactBaselinesStorage = await Task.detached(priority: .utility) {
                (try? AgentRequiredArtifactVerifier.captureBaseline(
                    paths: paths, policy: workspacePolicy, runID: taskID)) ?? []
            }.value
        }
        if councilConfiguration != nil,
           initialAgentState.councilRoleContextSnapshotStorage == nil {
            initialAgentState.councilRoleContextSnapshotStorage = try
                CouncilRoleContextPolicy.validatedSnapshot(
                    councilRepositoryContext
                )
            initialAgentState.councilRoleContextPreparationStorage = .frozen
        }
        initialAgentState.migrateCouncilReviewReceiptIfNeeded()
        if !context.resumesPersistedRun, let root = workspacePolicy?.workspaceRoot.path {
            initialAgentState.agentFolderContextStorage = .init(rootPath: root, promptBlock: folderPromptBlock)
        }
        if initialAgentState.workspaceInstructionSnapshotStorage == nil {
            initialAgentState.workspaceInstructionSnapshotStorage = workspaceInstructions
        }
        if initialAgentState.workspaceSkillSnapshotStorage == nil {
            initialAgentState.workspaceSkillSnapshotStorage = workspaceSkills
        }
        initialAgentState.contextCompactionCount = thread.compactionCount
        initialAgentState.tokenUsage = thread.contextTokens
        initialAgentState.tokenBudget = agentBudget.effectivePromptTokens
        // The current chat mode is enforced by each file/terminal approval
        // callback. A saved run cannot restore an obsolete permission profile.
        initialAgentState.permissionProfile = computerOnly
            ? [.computerControl] : Set(AgentRuntime.ToolPermission.allCases)
        if computerOnly, standaloneSkills != nil {
            // The frozen in-memory skill provider reads no paths. No workspace
            // file or terminal provider is registered by this capability.
            initialAgentState.permissionProfile.insert(.readOnly)
        }
        var initialCanonicalContext = initialAgentState.contextState
        initialCanonicalContext.budget = agentBudget
        initialCanonicalContext.currentPromptTokens = thread.contextTokens
        initialAgentState.contextState = initialCanonicalContext
        if initialAgentState.activeFiles.isEmpty {
            initialAgentState.activeFiles = Array(
                (previousActiveFiles + Array(agentContext.selectedFiles.prefix(4)))
                    .suffix(AgentContextEngine.maximumActiveFiles)
            )
        }
        let persistenceFence = AgentPersistenceFence()
        if !context.resumesPersistedRun,
           initialAgentState.toolCapabilityManifestPreparationStorage == nil,
           initialAgentState.toolCapabilityManifestStorage == nil,
           initialAgentState.toolCapabilityManifestSHA256Storage == nil {
            initialAgentState.toolCapabilityManifestPreparationStorage = .pending
            if let failure = persistAgentRuntimeState(
                initialAgentState,
                on: context.runRecord
            ) {
                persistenceFence.record(failure)
            }
            try persistenceFence.requireHealthy()
        }
        let capabilityCandidate = try AgentRuntime.ToolCapabilityManifest(
            registeredDefinitions: registeredToolDefinitions,
            modelVisibleSchemaJSON: visibleToolMetadata.schemaJSON,
            modelVisibleToolNames: visibleToolMetadata.names,
            permissionProfile: initialAgentState.permissionProfile,
            modelRuntime: currentModelRuntime,
            workspaceRoot: currentWorkspaceBinding,
            computerTarget: currentComputerBinding,
            mcpServers: currentMCPBindings,
            projectMemoryEnabled: effectiveProjectMemoryEnabled,
            automaticLongTaskContinuationEnabled:
                effectiveAutomaticLongTaskContinuationEnabled,
            computerApp: currentComputerApp
        )
        initialAgentState.toolCapabilityManifestStorage = capabilityCandidate
        initialAgentState.toolCapabilityManifestSHA256Storage = try capabilityCandidate.canonicalSHA256()
        initialAgentState.toolCapabilityManifestPreparationStorage = .frozen
        updateOwnedModel(context.runRecord) {
            $0.runtimeState = initialAgentState
        }
        if let failure = persistAgentRuntimeState(
            initialAgentState,
            on: context.runRecord
        ) {
            persistenceFence.record(failure)
        }
        try persistenceFence.requireHealthy()
        if !context.resumesPersistedRun { initialAgentState.lastAccessModeNoticeStorage = CommandHandlingPolicy.noticeKey(thread.workspaceAccessMode, commandsDisabled: thread.commandsDisabledStorage == true) }
        initialAgentState.harnessOwnsLoopsStorage = harness != nil ? true : nil
        let agentLoop = AgentRuntime.AgentLoop(
            toolRuntime: unifiedRuntime,
            initialState: initialAgentState,
            planningClock: context.planningClock
        )
        let executionContext = AgentRuntime.ToolExecutionContext(
            // The supervisor handle changes on Resume; evidence belongs to
            // the durable Agent task, not to this temporary execution lease.
            taskID: initialAgentState.id,
            workspaceRoot: workspacePolicy?.workspaceRoot,
            permissionProfile: initialAgentState.permissionProfile,
            taskContract: nil
        )
        let persistSnapshotOnMain: @MainActor @Sendable (AgentRuntime.AgentState) -> Void = {
            [weak self, runReference] state in
            let currentTokens: Int
            do { currentTokens = try threadReference.resolve().contextTokens }
            catch {
                persistenceFence.record(.init(operation: "resolve agent chat", detail: error.localizedDescription))
                return
            }
            var snapshot = state
            snapshot.nativeMemoryAdaptationStorage = context.nativeMemoryAdaptation
            let ledger = writeLedger.snapshot
            snapshot.writeLedgerStorage = ledger == AgentWriteLedger.Snapshot() ? state.writeLedgerStorage : ledger
            snapshot.tokenUsage = currentTokens
            let currentBudget = context.ggufAgentBudget ?? agentBudget
            snapshot.tokenBudget = currentBudget.effectivePromptTokens
            var canonicalContext = snapshot.contextState
            canonicalContext.currentPromptTokens = currentTokens
            canonicalContext.budget = currentBudget
            canonicalContext.updatedAt = .now
            snapshot.contextState = canonicalContext
            guard let self else { return }
            if let failure = self.persistAgentRuntimeState(snapshot, reference: runReference) {
                persistenceFence.record(failure)
            }
        }
        let persistStateOnMain: @MainActor @Sendable (AgentRuntime.AgentState) async -> Void = { [weak self] state in
            persistSnapshotOnMain(state)
            await self?.authorizePendingProjectProgress()
        }
        let persistState: @Sendable (AgentRuntime.AgentState) async -> Void = { state in
            let clock = AgentPassTimingScope.current?.clock
            let waiting = clock?.begin(.waitingForUI)
            await { @MainActor in
                waiting?.end()
                let saving = clock?.begin(.persistence)
                defer { saving?.end() }
                await persistStateOnMain(state)
            }()
        }
        context.checkpointPlanningTime = {
            if let state = await agentLoop.productionSnapshot() {
                Self.checkpointPlanningTime(state, destination: runReference, persist: persistSnapshotOnMain)
            }
        }
        defer { context.checkpointPlanningTime = nil }
        let goalControl: AgentGoalTurnControl? = nil
        context.runControlBoundary = {
            try Task.checkCancellation()
            if self.handoffPauseIntentRunID == runID {
                self.handoffPauseIntentRunID = nil
                self.userPauseIntentRunID = runID
                throw CancellationError()
            }
        }
        defer { context.runControlBoundary = nil }
        let steeringBoundary: @MainActor () async throws -> String? = {
            guard settings.computerAppAccess == nil, currentComputerBinding == nil,
                  initialAgentState.councilConfigurationStorage == nil else { return nil }
            try context.runControlBoundary?()
            let snapshot = await agentLoop.productionSnapshot()
            let applied = Set((snapshot?.steeringCorrectionsStorage ?? []).map(\.id))
            let pending = thread.queuedTurns.filter {
                !$0.isDeleted && $0.disposition == .steerCurrentRun
                    && $0.steeringRunID == initialAgentState.id && $0.admittedRunID == nil && !applied.contains($0.id)
            }.sorted { $0.createdAt < $1.createdAt }
            guard !pending.isEmpty else { return nil }
            let corrections = pending.map { AgentRuntime.SteeringCorrection(id: $0.id, text: $0.prompt, appliedAfterStep: 0) }
            let commitOnMain: @MainActor @Sendable (AgentRuntime.AgentState) throws -> Void = { proposed in
                guard let record = try runReference?.resolve() else {
                    throw AgentRuntime.ToolError.policyRejected("No saved task is available.")
                }
                try self.commitSteeringDelivery(proposed, turns: pending, in: thread, record: record)
            }
            try await agentLoop.deliverSteering(corrections) { proposed in
                try await commitOnMain(proposed)
            }
            try persistenceFence.requireHealthy()
            try Task.checkCancellation()
            return Self.steeringInstruction(corrections.map(\.text))
        }
        let readCoverage = RunReadCoverage()
        let reasoningRecoveryBudget = AgentReasoningRecoveryBudget()
        let updateActivity: @MainActor @Sendable (RunActivityState) -> Void = { [weak self] label in
            self?.setRunActivity(label)
        }
        // A green point (harness spec 5.4) is taken right after the passing check,
        // so a later call of the same pass is not part of it.
        let captureGreenPoint: @MainActor @Sendable () -> Void = { [weak self, weak context] in
            guard let self, let context, let identifier = context.runRecord?.id.uuidString.lowercased() else { return }
            context.harnessGreenPoint = self.harnessGreenPoint(runIdentifier: identifier, in: context.thread)
        }
        /// Writes one observability line into the run's execution trace, which
        /// is exactly where every previous investigation went looking and found
        /// nothing.
        let diagnosticLane = context.diagnosticLane
        diagnosticLane.installBatchSink { summaries in
            guard diagnosticLane.acceptsDelivery else { return }
            await agentLoop.noteDiagnostics(summaries, onState: { state in
                await { @MainActor in
                    guard diagnosticLane.acceptsDelivery else { return }
                    let saving = AgentPassTimingScope.current?.clock.begin(.persistence)
                    defer { saving?.end() }
                    persistSnapshotOnMain(state)
                }()
            })
        }
        let noteRunDiagnostic: @Sendable (String) async -> Void = { summary in
            diagnosticLane.record(summary, sink: nil)
        }
        if let index = workspaceSkills.indexStorage {
            let activeCount = await engine.retainedAgentTextTokenCount(index.prompt)
            await noteRunDiagnostic(index.diagnostic + " active-tokens=\(activeCount.map(String.init) ?? "unavailable")")
        }
        context.generationProgress = { await agentLoop.productionSnapshot()?.successfulGenerationProgressStorage ?? 0 }
        context.actionRecovery = AgentActionRecoveryAuthority(loop: agentLoop, onState: persistState,
                                                               checkPersistence: { try persistenceFence.requireHealthy() })
        context.recordRepetition = { [weak self, weak context] passID, progress, receipt, history in
            guard let self, let context else { throw CancellationError() }
            let count = await agentLoop.noteRepetitiveGeneration(passID: passID, startedAtProgress: progress,
                receipt: receipt.trace, history: history, onState: persistState)
            try persistenceFence.requireHealthy()
            try self.recordRepetitionNotice(passID: passID, thread: context.thread, runID: runID, runtime: runtime,
                                            reachedLimit: receipt.reachedLimit)
            return count
        }
        context.takeRepetitionInstruction = {
            let instruction = await agentLoop.takeGenerationRecoveryInstruction(onState: persistState)
            try persistenceFence.requireHealthy()
            return instruction
        }
        context.acknowledgeRepetitionInstruction = {
            await agentLoop.acknowledgeGenerationRecovery(onState: persistState)
            try persistenceFence.requireHealthy()
        }
        subagentBridge.repetition = AgentRepetitionAuthority(progress: context.generationProgress!,
            record: context.recordRepetition!, takeInstruction: context.takeRepetitionInstruction!, acknowledge: context.acknowledgeRepetitionInstruction!)
        subagentBridge.noteDiagnostic = noteRunDiagnostic
        subagentBridge.checkFailureStreaks = { await agentLoop.productionSnapshot()?.checkFailureStreaksStorage }
        subagentBridge.onState = { [weak self] childState in
            await agentLoop.recordSubagentWork(childState, onState: { state in
                await persistState(state)
                await MainActor.run {
                    self?.checkpointProjectProgress(state, thread: try? threadReference.resolve())
                }
            })
        }
        let registeredToolNames = registeredToolDefinitions.map(\.name)
        let computerOperations = Dictionary(uniqueKeysWithValues: registeredToolDefinitions.compactMap { definition in
            definition.effectiveComputerOperation.map { (definition.name, $0) }
        })
        let dispatchGate = MLXAgentToolDispatchGate(
            committedContentMutationEpoch: {
                await agentLoop.productionSnapshot()?
                    .committedContentMutationEpoch ?? 0
            },
            reexecutesCachedResult: { call, cached in
                guard let requirement = StaleVerificationReplayPolicy.requirement(of: call, cachedResult: cached),
                      let state = await agentLoop.productionSnapshot()
                else { return false }
                return !state.verifiedCompletionRequirements.contains(requirement)
            },
            computerToolNames: Set(computerOperations.keys)
        )
        // The tools of each server bound to a skill (frozen with the run): the
        // first such call while the skill is unread is answered by the app.
        let mcpSkillHolds: [String: MCPRunSkillBinding] = {
            guard let bindings = mcpRunSystemSnapshot?.skillBindings, !bindings.isEmpty, let mcp,
                  registeredToolNames.contains(FrozenSkillToolProvider.toolName) else { return [:] }
            return mcp.routes.compactMapValues { route in bindings.first { $0.server == route.serverName } }
        }()
        let routedDispatchCore: @Sendable (ToolCall) async throws -> String = { call in
            try Task.checkCancellation()
            try persistenceFence.requireHealthy()
            let runtimeCall = AgentRuntime.ToolCall(call)
            guard await unifiedRuntime.permission(for: runtimeCall.name) != nil else {
                harness?.recordUnroutedCall(name: runtimeCall.name, arguments: runtimeCall.arguments)
                return AgentToolCallRepairPolicy.unknownToolObservation(
                    name: runtimeCall.name, availableToolNames: registeredToolNames)
            }
            let arguments = call.function.arguments
            let target = call.function.name == "search_code"
                ? arguments["query"]?.asString()
                : arguments["path"]?.asString().map { ($0 as NSString).lastPathComponent }
            await updateActivity(.runningTool(call.function.name,
                target: target.flatMap { $0.isEmpty ? nil : $0 }))
            // The harness may answer a repeat itself, refuse a check over budget, or stop the run.
            let interception = harness?.intercept(runtimeCall)
            if case .stop(let report)? = interception { throw AgentRepetitionPause(harnessReport: report) }
            var harnessAnswer: AgentRuntime.ToolOutcome?
            if case .answer(let text, let rejected)? = interception {
                harnessAnswer = rejected ? .policyRejected(text) : .success(text)
            }
            var refusal: (@Sendable (AgentRuntime.ToolCall) async -> AgentRuntime.ToolOutcome)? = harnessAnswer.map { answer in { _ in answer } }
            // Held once per server: no approval, no server, a note in the transcript.
            if harnessAnswer == nil, let binding = mcpSkillHolds[runtimeCall.name],
               await agentLoop.takeMCPSkillHold(server: binding.server, skill: binding.skill) {
                let held = MCPSkillBindingPolicy.heldOutcome(binding)
                harnessAnswer = held
                refusal = { _ in
                    await sink(MCPSkillBindingPolicy.noticeToolName, binding.serverName, MCPSkillBindingPolicy.notice(binding), .succeeded)
                    return held
                }
            }
            let result = await agentLoop.execute(runtimeCall, context: executionContext,
                maximumAttempts: 1, onState: { state in await persistState(state) },
                beforeProvider: { try persistenceFence.requireHealthy() },
                committedMutations: { await mutationLedger.receipts(for: $0) },
                refusal: refusal)
            // The call may have been the model's `git init`, or the first command
            // that made a build folder: the app's own folders stay out of its commits.
            if let workspacePolicy {
                WorkspaceGitExclude.ensure(policy: workspacePolicy, afterProjectCommand: result.projectCommandReceipt != nil)
            }
            var feedback = AgentHarnessRunMonitor.CallFeedback()
            if result.error != .cancelled, let harness {
                feedback = harness.recordCall(runtimeCall, result: result, answeredByHarness: harnessAnswer != nil,
                    failedTests: await agentLoop.productionSnapshot()?.failedTestRunRecord)
                if harness.takeGreenPointRequest() { await captureGreenPoint() }
            }
            try Task.checkCancellation()
            try persistenceFence.requireHealthy()
            if result.error == .cancelled { throw CancellationError() }
            if result.error == .repetitiveGenerationPause { throw AgentRepetitionPause() }
            // Lost or changed app access pauses the run here; the model would
            // only repeat the refused call.
            if let reason = AgentRuntime.ComputerRunPausePolicy.pause(after: result) {
                throw ToolExecutionError.computerRecoveryRequired(reason)
            }
            await updateActivity(.preparingNextStep)
            return feedback.applied(to: result.content)
        }
        let routedDispatch: @Sendable (ToolCall) async throws -> String = { call in
            // A vanished folder ends the run instead of feeding the model errors:
            // checked before the call, and after it for a call that removed it.
            if let runWorkspaceBinding, !AgentWorkspacePresencePolicy.isPresent(runWorkspaceBinding) {
                throw ToolExecutionError.workspaceFolderRemoved(path: runWorkspaceBinding.path, byAgentTool: nil)
            }
            let removal = runWorkspaceBinding.map {
                ToolExecutionError.workspaceFolderRemoved(path: $0.path, byAgentTool: call.function.name)
            }
            let observation: String
            do {
                observation = try await routedDispatchCore(call)
            } catch {
                if let runWorkspaceBinding, let removal, !(error is CancellationError),
                   !AgentWorkspacePresencePolicy.isPresent(runWorkspaceBinding) { throw removal }
                throw error
            }
            if let runWorkspaceBinding, let removal, !AgentWorkspacePresencePolicy.isPresent(runWorkspaceBinding) {
                throw removal
            }
            return observation
        }
        // A write_file stopped while it streamed (see AgentStreamedWriteDetector)
        // is recorded here: the same run record, tool row and transcript entry
        // as any failed call, with no provider and therefore no file operation.
        let streamedWriteGuard = streamedWriteRefusals?.check
        let refuseStreamedWrite: (@Sendable (ToolCall, AgentWriteRefusal) async throws -> String)?
        if let refusals = streamedWriteRefusals {
            refuseStreamedWrite = { call, refusal in
                try Task.checkCancellation()
                try persistenceFence.requireHealthy()
                let name = (refusal.path as NSString).lastPathComponent
                await updateActivity(.runningTool(call.function.name, target: name.isEmpty ? nil : name))
                let result = await agentLoop.execute(AgentRuntime.ToolCall(call), context: executionContext,
                    maximumAttempts: 1, onState: { state in await persistState(state) },
                    beforeProvider: { try persistenceFence.requireHealthy() },
                    refusal: { effective in
                        await ToolMutationPresentationContext.withCall(
                            identifier: effective.id, toolName: effective.name,
                            requestText: ToolMutationPresentationContext.requestText(
                                toolName: effective.name, arguments: effective.arguments)
                        ) { await refusals.report(refusal) }
                    })
                var feedback = AgentHarnessRunMonitor.CallFeedback()
                if result.error != .cancelled, let harness {
                    feedback = harness.recordCall(AgentRuntime.ToolCall(call), result: result,
                        failedTests: await agentLoop.productionSnapshot()?.failedTestRunRecord)
                }
                try Task.checkCancellation()
                try persistenceFence.requireHealthy()
                if result.error == .cancelled { throw CancellationError() }
                await updateActivity(.preparingNextStep)
                return feedback.applied(to: result.content)
            }
        } else {
            refuseStreamedWrite = nil
        }
        let reviewTextCompletion: @Sendable (String) async -> AgentRuntime.CompletionReview = { _ in
            await agentLoop.reviewAppWindowCompletion(onState: persistState)
        }
        let reviewToolPassAnswer = reviewTextCompletion
        let requestPostVerificationFinalization: @Sendable () async -> AgentRuntime.PostVerificationFinalizationReview = {
            .unavailable([])
        }
        let enforceCanonicalCompletion: @Sendable () async throws -> Void = {
            try persistenceFence.requireHealthy()
        }

        let appOwnedCouncilReceipt: AgentRuntime.DurableToolExchange? = nil
        let durableCouncilReceipt: AgentRuntime.DurableToolExchange? = nil
        let councilSynthesisReceipt: AgentRuntime.DurableToolExchange? = nil

        // Freeze instructions for the entire run. Memory changes become available
        // on the next run; tool results already acknowledge changes in this run.
        let frozenRunSystem = context.frozenAgentSystem ?? system
        if context.frozenAgentSystem == nil { context.frozenAgentSystemBlocks = systemBlocks }
        context.frozenAgentSystem = frozenRunSystem
        system = frozenRunSystem
        let refreshMemorySystem: @MainActor @Sendable () async throws -> String = { frozenRunSystem }

        // A Chat plan is delivered back to the model as in Agent mode once the
        // model made one; the "plan first" reminder is Agent mode's alone.
        let currentPlan: @MainActor @Sendable () async -> String? = {
            let state = await agentLoop.productionSnapshot()
            if offersChatPlan, state?.planCreatedStorage != true { return nil }
            return AgentPlanning.injection(state)
        }
        let planReminder: @MainActor @Sendable () async -> String? = {
            var notices: [String] = []
            if let notice = await agentLoop.takeAccessModeNotice(thread.workspaceAccessMode, commandsDisabled: thread.commandsDisabledStorage == true) { notices.append(notice) }
            if !offersChatPlan, let notice = await agentLoop.takePlanFreshnessReminder() { notices.append(notice) }
            guard !notices.isEmpty else { return nil }
            if let state = await agentLoop.productionSnapshot() { persistSnapshotOnMain(state) }
            return notices.joined(separator: "\n\n")
        }
        let planFinalReminder: @MainActor @Sendable () async -> String? = {
            if !offersChatPlan, let reminder = await agentLoop.takePlanFinalReminder() { return reminder }
            guard let workspacePolicy else { return nil }
            let review = await agentLoop.reviewEmptyTestCompletion(paths: changedTestPaths(), workspace: workspacePolicy, onState: persistState)
            harness?.log?.noteEmptyTestsAtFinish(review.remaining)
            return review.reminder
        }
        let currentAgentState: @MainActor @Sendable () async -> AgentRuntime.AgentState? = {
            await agentLoop.productionSnapshot()
        }
        // Marks each pass as planning or acting; both reason with the chosen
        // limit. Only a run with the plan tool is marked (the state store
        // answers nil otherwise).
        let reasoningBudgetKind: @MainActor @Sendable (Bool, Bool) async -> AgentReasoningBudgetKind? = { firstPass, ownerInstruction in
            offersChatPlan ? nil : await agentLoop.takeReasoningBudgetKind(firstPass: firstPass, ownerInstruction: ownerInstruction)
        }

        if engine.isGGUFLoaded {
            var messages = [GGUFChatMessage(role: "system", content: system)]
            var ggufHistoryCount = historySelection.ggufMessages.count
            let ggufFollowUpEligible = !context.resumesPersistedRun && !context.requiresCanonicalRecovery
                && councilSynthesisReceipt == nil && context.agentAttachments == nil
                && settings.computerAppAccess == nil
            if let councilSynthesisReceipt {
                messages.append(GGUFChatMessage(role: "user", content: prompt))
                messages.append(contentsOf: try GGUFAgentTranscriptPolicy
                    .exchangeMessages(for: [councilSynthesisReceipt]))
            } else if context.requiresCanonicalRecovery,
               let state = context.runRecord?.runtimeState {
                messages.append(contentsOf: try GGUFAgentTranscriptPolicy
                    .boundedCanonicalMessages(
                        from: state,
                        backoffLevel: context.canonicalRecoveryBackoffLevel
                    ))
            } else {
                // A follow-up continues the previous run's exact transcript,
                // tool calls and results included, instead of its answer text.
                let carriedTranscript = GGUFAgentTranscriptContinuationPolicy.usableMessages(
                    ggufAgentTranscriptContinuations.removeValue(forKey: thread.runtimeDescriptor.identity),
                    loadedModelIdentifier: engine.loadedModel?.id,
                    latestHistoryUser: Self.latestHistoryUserTurn(
                        in: thread, excludingUserMessage: context.userMessage, excluding: assistantMessage
                    ),
                    compactionCount: thread.compactionCount,
                    isEligibleRun: ggufFollowUpEligible && appOwnedCouncilReceipt == nil
                )
                if carriedTranscript != nil {
                    await noteRunDiagnostic("follow-up continues the previous GGUF run's exact transcript")
                }
                ggufHistoryCount = (carriedTranscript ?? historySelection.ggufMessages).count
                messages.append(contentsOf: carriedTranscript ?? historySelection.ggufMessages)
                messages.append(GGUFChatMessage(role: "user", content: prompt))
                if let appOwnedCouncilReceipt {
                    messages.append(contentsOf: try GGUFAgentTranscriptPolicy
                        .exchangeMessages(for: [appOwnedCouncilReceipt]))
                }
            }
            if context.resumesPersistedRun, let state = context.runRecord?.runtimeState,
               state.generationRecoveryPendingStorage == true, let text = state.generationRecoveryTextStorage, !text.isEmpty {
                messages.append(.init(role: "assistant", content: text))
            }
            messages = try await agentGGUFAttachmentMessages(
                messages,
                taskIndex: context.requiresCanonicalRecovery ? 1 : ggufHistoryCount + 1,
                context: context
            )
            try await performGGUFAgentTurns(
                messages: messages,
                originalPrompt: prompt,
                overviewRequest: overviewRequest,
                noToolCallLimits: noToolCallLimits,
                keepsTranscriptForFollowUp: ggufFollowUpEligible && appOwnedCouncilReceipt == nil,
                tools: agentToolSpecs,
                settings: settings,
                context: context,
                runID: runID,
                runtime: runtime,
                reviewTextCompletion: reviewTextCompletion,
                reviewToolPassAnswer: reviewToolPassAnswer,
                forceCouncilSynthesis: councilSynthesisReceipt != nil,
                requestPostVerificationFinalization:
                    requestPostVerificationFinalization,
                onToolOutputShortened: { reason in
                    await readCoverage.invalidateEverything()
                    await noteRunDiagnostic(reason)
                },
                onContextCompacted: { reason, measuredTokens, historyChanged in
                    if historyChanged { await readCoverage.invalidateEverything() }
                    await agentLoop.noteDiagnostic(reason, contextCompacted: historyChanged, compactedPromptTokens: measuredTokens,
                        onState: { state in await persistState(state) })
                },
                notePassDiagnostic: noteRunDiagnostic,
                reasoningRecoveryBudget: reasoningRecoveryBudget,
                dispatch: routedDispatch,
                goalControl: goalControl,
                steeringBoundary: steeringBoundary,
                refreshSystem: refreshMemorySystem,
                currentPlan: currentPlan,
                planReminder: planReminder,
                planFinalReminder: planFinalReminder,
                currentAgentState: durableCouncilReceipt == nil ? currentAgentState : nil,
                reasoningBudgetKind: reasoningBudgetKind
            )
            try await enforceCanonicalCompletion()
            return
        }

        try Task.checkCancellation()
        setRunActivity(
            .text(computerOnly ? "Preparing Computer task…" : "Exploring project…")
        )
        // Agent sessions are always created fresh, so this preflight sees the
        // exact system/history/prompt/tool shape subsequently given to
        // `agentStream`.
        var restoredPromptMessages: [Chat.Message]?
        if !engine.isExternalMLXLoaded, !thread.isTemporary, let record = context.runRecord {
            let cacheSettings: [String: Any] = [
                "system": system, "tools": agentToolSpecs,
                "thinking": settings.thinkingEnabled, "reasoning": settings.reasoningStrength.rawValue,
                "kvMode": settings.generationSettings.kvCacheMode.rawValue,
                "kvGroupSize": settings.generationSettings.kvGroupSize,
                "quantizedKVStart": settings.generationSettings.quantizedKVStart,
                "maxKVSize": settings.generationSettings.maxKVSize,
            ]
            if let data = try? JSONSerialization.data(withJSONObject: cacheSettings, options: [.sortedKeys]) {
                let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
                await engine.configureAgentPromptCache(chatID: thread.id, taskID: record.id,
                    allowsRestore: context.resumesPersistedRun, promptSettings: digest)
                if context.resumesPersistedRun, let state = record.runtimeState,
                   let transcript = await engine.agentPromptCacheTranscript() {
                    restoredPromptMessages = AgentPromptCacheTranscript.restored(transcript, system: system, state: state)
                }
            }
        }
        var canonicalRecoveryMessages: [Chat.Message]? = {
            if let restoredPromptMessages { return restoredPromptMessages }
            guard context.requiresCanonicalRecovery,
                  let state = context.runRecord?.runtimeState
            else { return nil }
            return MLXFullHistoryTranscriptPolicy.boundedCanonicalMessages(
                from: state,
                backoffLevel: context.canonicalRecoveryBackoffLevel
            )
        }()
        if context.resumesPersistedRun, let state = context.runRecord?.runtimeState,
           state.generationRecoveryPendingStorage == true, let text = state.generationRecoveryTextStorage, !text.isEmpty {
            canonicalRecoveryMessages = (canonicalRecoveryMessages ?? history + [.user(prompt)]) + [.assistant(text)]
        }
        let preflightSystem = system
        // A follow-up extends the exact transcript the previous run's cache
        // ends with, instead of re-rendering condensed history from messages.
        let carriedTranscript = AgentTranscriptContinuationPolicy.usableMessages(
            agentTranscriptContinuations.removeValue(forKey: thread.runtimeDescriptor.identity),
            loadedModelIdentifier: engine.loadedModel?.id,
            liveSessionID: engine.liveAgentContinuationSessionID,
            fingerprintMatches: engine.agentContinuationMatches(
                system: preflightSystem,
                tools: ComputerAppObservationPrompt.toolsForPass(
                    agentToolSpecs, enabled: settings.computerAppAccess != nil,
                    hasObservation: context.computerObservation != nil),
                thinkingEnabled: settings.thinkingEnabled,
                reasoningStrength: settings.reasoningStrength
            ),
            isEligibleRun: !context.resumesPersistedRun && canonicalRecoveryMessages == nil
                && councilSynthesisReceipt == nil && appOwnedCouncilReceipt == nil
                && context.agentAttachments == nil && settings.computerAppAccess == nil
        )
        let turnHistory = carriedTranscript ?? history
        if carriedTranscript != nil {
            await noteRunDiagnostic("follow-up continues the previous run's exact transcript")
        }
        var agentPreflightMessages: [Chat.Message]
        if let councilSynthesisReceipt {
            agentPreflightMessages = [.system(preflightSystem), .user(prompt)]
                + MLXFullHistoryTranscriptPolicy.exchangeMessages(
                    for: [councilSynthesisReceipt]
                )
                + [.user(AgentOverviewPolicy.councilFinalizationPrompt)]
        } else if let canonicalRecoveryMessages {
            agentPreflightMessages = [.system(preflightSystem)] + canonicalRecoveryMessages
        } else if let appOwnedCouncilReceipt {
            agentPreflightMessages = [.system(preflightSystem)]
                + history
                + [.user(prompt)]
                + MLXFullHistoryTranscriptPolicy.exchangeMessages(
                    for: [appOwnedCouncilReceipt]
                )
        } else {
            agentPreflightMessages = ChatContentPolicy.contextPreflightMessages(
                instructions: preflightSystem,
                history: turnHistory,
                prompt: prompt
            )
        }
        agentPreflightMessages = try await agentMLXAttachmentMessages(
            agentPreflightMessages,
            taskIndex: context.requiresCanonicalRecovery ? 1 : turnHistory.count + 1,
            context: context
        )
        let preflightComputerObservation = try computerMLXObservation(context: context)
        let exactPromptTokenCount = try await engine.preflightTextContext(
            messages: agentPreflightMessages,
            tools: councilSynthesisReceipt == nil ? ComputerAppObservationPrompt.toolsForPass(
                agentToolSpecs, enabled: settings.computerAppAccess != nil,
                hasObservation: context.computerObservation != nil) : nil,
            thinkingEnabled: councilSynthesisReceipt == nil
                ? settings.thinkingEnabled : false,
            reasoningStrength: councilSynthesisReceipt == nil
                ? settings.reasoningStrength : .none,
            computerObservation: preflightComputerObservation
        )
        try Task.checkCancellation()
        try enforceMLXPrefillSafety(
            promptTokens: exactPromptTokenCount,
            engine: engine
        )
        // The pass loop checks the actual context edge and compacts there.
        // Agent runs intentionally receive a fresh session so every run owns
        // its exact approval and tool-dispatch closures. The full history is
        // prefilled again, therefore its completion report starts a new meter.
        try beginFullHistoryContextMeter(
            for: thread,
            runID: runID,
            runtime: runtime
        )
        try replaceContextMeter(
            with: exactPromptTokenCount,
            for: thread,
            runID: runID,
            runtime: runtime
        )
        setRunActivity(.readingContext(tokens: exactPromptTokenCount, etaSeconds: nil, phase: .processing))
        var agentParameters = settings.parameters
        agentParameters.maxTokens = GenerationPolicy.boundedAgentPassMaxTokens(
            settings.generationSettings.maxTokens
        )
        guard (context.currentMessage ?? context.assistantMessage) != nil else {
            throw CancellationError()
        }
        // Every Agent pass is now scheduled by AgentTurnDriver. Ordinary
        // chat retains its native persistent ChatSession path.
        try await performMLXAgentTurns(
            system: system,
            history: turnHistory,
            prompt: prompt,
            overviewRequest: overviewRequest,
            noToolCallLimits: noToolCallLimits,
            canonicalRecoveryState: context.requiresCanonicalRecovery
                ? context.runRecord?.runtimeState
                : nil,
            restoredPromptMessages: restoredPromptMessages,
            appOwnedCouncilReceipt: durableCouncilReceipt,
            forceCouncilSynthesis: councilSynthesisReceipt != nil,
            canonicalRecoveryBackoffLevel:
                context.canonicalRecoveryBackoffLevel,
            tools: agentToolSpecs,
            parameters: agentParameters,
            settings: settings,
            context: context,
            runID: runID,
            runtime: runtime,
            dispatchGate: dispatchGate,
            reviewTextCompletion: reviewTextCompletion,
            reviewToolPassAnswer: reviewToolPassAnswer,
            requestPostVerificationFinalization:
                requestPostVerificationFinalization,
            onToolOutputShortened: { reason in
                await readCoverage.invalidateEverything()
                await noteRunDiagnostic(reason)
            },
            onContextCompacted: { reason, measuredTokens, historyChanged in
                if historyChanged { await readCoverage.invalidateEverything() }
                await agentLoop.noteDiagnostic(reason, contextCompacted: historyChanged, compactedPromptTokens: measuredTokens,
                        onState: { state in await persistState(state) })
                try persistenceFence.requireHealthy()
            },
            notePassDiagnostic: noteRunDiagnostic,
            reasoningRecoveryBudget: reasoningRecoveryBudget,
            dispatch: routedDispatch,
            goalControl: goalControl,
            steeringBoundary: steeringBoundary,
            refreshSystem: refreshMemorySystem,
            currentPlan: currentPlan,
            planReminder: planReminder,
            planFinalReminder: planFinalReminder,
            currentAgentState: currentAgentState,
            reasoningBudgetKind: reasoningBudgetKind,
            streamedWriteGuard: streamedWriteGuard,
            refuseStreamedWrite: refuseStreamedWrite
        )
        guard let current = context.currentMessage ?? context.assistantMessage else {
            throw CancellationError()
        }
        updateOwnedModel(current) {
            $0.content = MLXOutputNormalizer.sanitizedText(current.content)
        }
        try await enforceCanonicalCompletion()
    }
}

extension ChatController {
    static func checkpointPlanningTime(_ state: AgentRuntime.AgentState, destination: ChatRunReference?,
                                       persist: (AgentRuntime.AgentState) -> Void) {
        do { _ = try destination?.resolve() }
        catch ChatPersistenceError.missingModel { return }
        catch ChatPersistenceError.detachedModel { return }
        catch { /* The normal persistence path reports genuine storage failures. */ }
        persist(state)
    }

    private static let memoryReviewInstruction = "Silently review this turn. What durable facts or procedures should be saved? Return only JSON {\"user\":[],\"project\":[]} with short strings, at most 1024 characters total. Project facts become AGENTS.md Notes: at most 5 short lines. Save only facts supported by this conversation; omit temporary results and secrets. Do not call tools."
    private static let compactionMemoryInstruction = "Silently write important state to memory now: requirements, unresolved errors, current work, next step. Return only JSON {\"user\":[],\"project\":[]} with short strings, at most 1024 characters total. Project facts become AGENTS.md Notes: at most 5 short lines. Save only supported state; omit secrets. Do not call tools."

    private func hasEnabledAgentReviewScope(settings: ChatRunSettings, chat: ChatRuntimeIdentity, beforeCompaction: Bool) -> Bool {
        guard !Task.isCancelled, let current = try? persistence.runtimeDescriptor(for: chat) else { return false }
        // This helper generates another model answer over the full transcript
        // and saves what the model chose without the person reviewing it.
        // Memory access alone must not opt a chat into that, before a
        // compaction or after an answer: the review setting decides both.
        guard settings.agentMemoryReviewEnabled && current.agentMemoryReviewEnabled else { return false }
        return (settings.userMemoryEnabled && current.userMemoryEnabled)
            || (settings.projectMemoryEnabled && current.projectMemoryEnabled
                && current.projectPath == settings.projectPath)
    }

    func reviewAgentMemory(system: String, messages: [Chat.Message], tools: [ToolSpec],
                          settings: ChatRunSettings, runtime: RuntimeCoordinator,
                          chat: ChatRuntimeIdentity, beforeCompaction: Bool = false,
                          expectedWorkspace: AgentRuntime.WorkspaceRootBinding? = nil,
                          diagnostic: @escaping @Sendable (String) async -> Void = { _ in }) async {
        if beforeCompaction, let thread = try? projectProgressSession?.threadReference.resolve() {
            await checkpointProjectProgressBeforeCompaction(thread: thread)
        }
        let instruction = beforeCompaction ? Self.compactionMemoryInstruction : Self.memoryReviewInstruction
        let progressTaskID = projectProgressSession?.taskID
        guard hasEnabledAgentReviewScope(settings: settings, chat: chat, beforeCompaction: beforeCompaction),
              runtime.structuredMemory != nil, !Task.isCancelled else { return }
        let timing = AgentPassTiming()
        let previousPassID = runtime.engine.contextInspection?.currentPassID
        // The review before a compaction runs inside the pass that compacts. Its
        // producer reports repetition, calls and stops to the task's pass capture,
        // so it gets one of its own: otherwise a repeated review answer marks that
        // pass as repeated, drops the pass's call and becomes the chat's reply.
        let reviewCapture = AgentPassScope.current == nil ? nil : AgentPassCapture()
        await AgentPassTimingScope.$current.withValue(timing) {
        await AgentPassScope.$current.withValue(reviewCapture) {
        await runtime.engine.withPreservedAgentContinuation {
            var parameters = settings.parameters
            parameters.maxTokens = 512
            var output = ""
            do {
                let reviewMessages = messages + [.user(instruction)]
                let tokens = try await runtime.engine.preflightTextContext(
                    messages: [.system(system)] + reviewMessages, tools: tools,
                    thinkingEnabled: settings.thinkingEnabled, reasoningStrength: settings.reasoningStrength)
                guard hasEnabledAgentReviewScope(settings: settings, chat: chat, beforeCompaction: beforeCompaction) else { return }
                guard let window = runtime.engine.effectiveContextTokens else { return }
                let remaining = window - tokens
                guard remaining > 0 else { return }
                parameters.maxTokens = min(512, remaining)
                try Task.checkCancellation()
                let stream = try await runtime.engine.fullHistoryAgentPassStream(system: system,
                    messages: reviewMessages, tools: tools,
                    parameters: parameters, thinkingEnabled: settings.thinkingEnabled,
                    reasoningStrength: settings.reasoningStrength)
                for try await event in stream {
                    try Task.checkCancellation()
                    if case .chunk(let text) = event { output += text }
                    if output.utf8.count > 16_384 { break }
                }
                await runtime.engine.finishAgentPass(cancel: Task.isCancelled)
                try Task.checkCancellation()
                await saveProjectProgressNotes(output, chat: chat, taskID: progressTaskID)
                try runtime.structuredMemory?.saveAgentReview(output, chat: chat,
                    userEnabled: settings.userMemoryEnabled, projectEnabled: settings.projectMemoryEnabled,
                    projectPath: settings.projectPath, expectedWorkspace: expectedWorkspace)
            } catch {
                await runtime.engine.finishAgentPass(cancel: true)
            }
        }
        }
        }
        if let passID = runtime.engine.contextInspection?.currentPassID, passID != previousPassID {
            let wall = timing.advance()
            runtime.engine.contextInspection?.recordWallTime(wall, passID: passID)
            await diagnostic(wall.line)
        }
    }

    func reviewAgentMemory(messages: [GGUFChatMessage], tools: [ToolSpec],
                          settings: ChatRunSettings, runtime: RuntimeCoordinator,
                          chat: ChatRuntimeIdentity, beforeCompaction: Bool = false,
                          expectedWorkspace: AgentRuntime.WorkspaceRootBinding? = nil,
                          diagnostic: @escaping @Sendable (String) async -> Void = { _ in }) async {
        if beforeCompaction, let thread = try? projectProgressSession?.threadReference.resolve() {
            await checkpointProjectProgressBeforeCompaction(thread: thread)
        }
        let instruction = beforeCompaction ? Self.compactionMemoryInstruction : Self.memoryReviewInstruction
        let progressTaskID = projectProgressSession?.taskID
        guard hasEnabledAgentReviewScope(settings: settings, chat: chat, beforeCompaction: beforeCompaction),
              runtime.structuredMemory != nil, !Task.isCancelled else { return }
        let timing = AgentPassTiming()
        let previousPassID = runtime.engine.contextInspection?.currentPassID
        await AgentPassTimingScope.$current.withValue(timing) {
        var output = ""
        do {
            let parameters = settings.parameters
            let reviewMessages = messages + [.init(role: "user", content: instruction)]
            let toolPrompt = try GGUFToolProtocol.promptMetadata(for: tools)
            let tokens = try await runtime.engine.preflightGGUFContext(
                messages: reviewMessages, maximumOutputTokens: 1,
                reasoningStrength: settings.reasoningStrength, toolPrompt: toolPrompt)
            guard hasEnabledAgentReviewScope(settings: settings, chat: chat, beforeCompaction: beforeCompaction) else { return }
            var maximumOutputTokens = 512
            if let tokens {
                guard let window = runtime.engine.effectiveContextTokens else { return }
                let remaining = window - tokens
                guard remaining > 0 else { return }
                maximumOutputTokens = min(maximumOutputTokens, remaining)
            }
            try Task.checkCancellation()
            let stream = try runtime.engine.ggufStream(
                messages: reviewMessages,
                temperature: Double(parameters.temperature), topP: Double(parameters.topP),
                topK: parameters.topK, sampling: parameters, maximumOutputTokens: maximumOutputTokens,
                reasoningStrength: settings.reasoningStrength,
                toolPrompt: toolPrompt, isAgentMemoryReview: true)
            for try await event in stream {
                try Task.checkCancellation()
                if case .chunk(let text) = event { output += text }
                if output.utf8.count > 16_384 { break }
            }
            await runtime.engine.finishAgentPass(cancel: Task.isCancelled)
            try Task.checkCancellation()
            // Inkling's raw blocks become `<think>` text and the answer the review parsers read.
            if InklingToolProtocol.hasRouting(output) { output = InklingToolProtocol.decoded(output).text }
            await saveProjectProgressNotes(output, chat: chat, taskID: progressTaskID)
            try runtime.structuredMemory?.saveAgentReview(output, chat: chat,
                userEnabled: settings.userMemoryEnabled, projectEnabled: settings.projectMemoryEnabled,
                projectPath: settings.projectPath, expectedWorkspace: expectedWorkspace)
        } catch {
            await runtime.engine.finishAgentPass(cancel: true)
        }
        }
        if let passID = runtime.engine.contextInspection?.currentPassID, passID != previousPassID {
            let wall = timing.advance()
            runtime.engine.contextInspection?.recordWallTime(wall, passID: passID)
            await diagnostic(wall.line)
        }
    }
}

/// The owner side of the empty-test check: the test files this run wrote or
/// changed and has not restored. It lives here because services do not know
/// the chat store's records.
extension EmptyTestReport {
    @MainActor
    static func changedPaths(in checkpoints: [FileCheckpointRecord], runIdentifier: String) -> [String] {
        checkpoints.compactMap { checkpoint in
            guard checkpoint.runIdentifier == runIdentifier, checkpoint.restoredAt == nil,
                  checkpoint.resultingSHA256 != nil, checkpoint.resultingSHA256 != checkpoint.previousSHA256,
                  FailedTestRunRecord.isTestPath(checkpoint.relativePath) else { return nil }
            return checkpoint.relativePath
        }
    }
}
