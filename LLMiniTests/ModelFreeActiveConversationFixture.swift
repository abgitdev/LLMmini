import Foundation
import SwiftData
import MLXLMCommon

@testable import LLMini

/// A genuine active Agent controller for hosting ConversationView without model
/// weights. All SwiftData containers are in-memory; the only owned disk object
/// is a newly created UUID child of the repository's `.local/fixtures`.
/// LLMINI_NATIVE_DISCLOSURE_WORKSPACE_ROOT must select that existing directory;
/// there is no temporary-directory/Desktop fallback. The default emits nothing
/// initially. The optional two-read mode creates only its two declared tiny
/// inputs, then performs real read_file calls before holding a second pass.
/// Optional bounded artificial chunks exercise the real controller stream drain;
/// they are NOT native inference, model tokens or tool calls.
///
/// The caller may append explicitly synthetic StoredMessage tool rows to
/// `thread` and update `assistantMessage.content` after start returns. Those rows
/// are presentation fixtures, NOT actual runtime receipts or tool execution.
/// Close/detach the hosted view, then ALWAYS await stopAndCleanup(), including
/// on assertion failure. A process-level watchdog remains necessary for a main
/// thread layout deadlock; uncertain/incomplete cleanup must retain the folder.
@MainActor
final class ModelFreeActiveConversationFixture {
    enum ReadPassProfile {
        case combined
        case release173Topology
    }

    struct ReadFixture: Sendable {
        let relativePath: String
        let content: String
        let lineCount: Int
    }

    let thread: ChatThread
    let runtime: RuntimeCoordinator
    let library: ModelLibrary
    let store: ChatStore
    let controller: ChatController
    let routing: ChatModelRouting?
    let workspaceURL: URL

    var engine: LLMEngine { runtime.engine }
    var assistantMessage: StoredMessage? {
        thread.sortedMessages.last { !$0.isUser && !$0.isTool }
    }
    var hasReadySyntheticCatalog: Bool {
        !library.isScanning && library.scanError == nil && library.models == [model]
    }
    var expectedToolCount: Int { readFixtures.count + (topologyTransitionCompleted ? 1 : 0) }
    var expectedPassCount: Int {
        profile == .release173Topology ? (topologyTransitionCompleted ? 4 : 3) : (readFixtures.isEmpty ? 1 : 2)
    }
    var expectedAssistantSegmentCount: Int { expectedPassCount }

    private static let preToolNarration = "Synthetic pre-tool narration: inspecting the two fixture files."
    // Exact visible prose captured from Release 173. These are test-generator
    // chunks, not a claim that a model or process executed this described plan.
    private static let topologyNarrations = [
        """
        I need to follow the exact order specified: 1. First, call read_file for Greeting.swift
        2. Call read_file for CodingFixtureTests.swift
        3. Run the focused test BEFORE changing anything
        4. Observe the failing assertion
        5. Then use edit_file on Greeting.swift to replace "Hello, " + name with GreetingFormatter.format(name: name)
        6. Create GreetingFormatter.swift with the specified content
        7. git_add both files
        8. git_diff with scope=staged
        9. Run the focused test again
        10. Answer briefly Let's start:
        """,
        "Now read the test file:",
        "Now run the focused test BEFORE making any changes:",
    ]
    private static let missingReadPath = "release173-topology-intentionally-missing.probe"
    private let profile: ReadPassProfile
    private let readFixtures: [ReadFixture]
    private let readCalls: [MLXLMCommon.ToolCall]
    private let missingReadCall: MLXLMCommon.ToolCall?
    private var createdReadFiles: [ReadFixture] = []
    private let model: DiscoveredModel
    private let container: SwiftData.ModelContainer
    private let context: SwiftData.ModelContext
    private let streamProbe: ModelFreeHeldStreamProbe
    private var workspaceBinding: AgentRuntime.WorkspaceRootBinding?
    private var createdWorkspace = false
    private var cleanedUp = false
    private var topologyTransitionStarted = false
    private var topologyTransitionCompleted = false
    private var topologyRunID: UUID?
    private var topologyReadIdentities: [ObjectIdentifier] = []
    private var topologyAssistantIdentities: [ObjectIdentifier] = []

    /// Requires a fresh unowned RAM object, or explicit same-store temporary
    /// admission with verified in-memory configurations. Existing messages,
    /// runs and workspace selections are always rejected before model setup.
    static func start(
        thread: ChatThread,
        prompt: String,
        readFixtures: [ReadFixture] = [],
        profile: ReadPassProfile = .combined,
        inMemoryStore: ChatStore? = nil,
        runtimeOwners: DualModelRuntimeOwners? = nil,
        appObservationPermissionCheck: (@MainActor () -> AppObservationPermissionPolicy.Missing)? = nil
    ) async throws -> ModelFreeActiveConversationFixture {
        if let inMemoryStore {
            // ContentView's sidebar/split must see the SAME store-owned graph
            // as its active conversation. Admit only a fresh temporary thread
            // in a verified RAM-only container, never an arbitrary live chat.
            guard inMemoryStore.threads.contains(where: { $0 === thread }),
                  thread.isTemporary,
                  let storedContext = thread.modelContext,
                  !storedContext.container.configurations.isEmpty,
                  storedContext.container.configurations.allSatisfy(\.isStoredInMemoryOnly) else {
                throw ModelFreeConversationError.invalidThread
            }
        } else if thread.modelContext != nil {
            throw ModelFreeConversationError.invalidThread
        }
        guard thread.messages.isEmpty,
              thread.runRecords.isEmpty,
              thread.projectPath == nil,
              thread.projectBookmarkData == nil else {
            throw ModelFreeConversationError.invalidThread
        }
        try validateReadFixtures(readFixtures)
        guard profile != .release173Topology || (
            readFixtures.count == 2
                && readFixtures.allSatisfy { $0.relativePath.lowercased() != missingReadPath.lowercased() }
        ) else { throw ModelFreeConversationError.invalidReadFixtures }
        let fixture = try ModelFreeActiveConversationFixture(
            thread: thread, readFixtures: readFixtures, profile: profile,
            inMemoryStore: inMemoryStore, runtimeOwners: runtimeOwners,
            appObservationPermissionCheck: appObservationPermissionCheck
        )
        do {
            try await fixture.begin(prompt: prompt)
            return fixture
        } catch {
            let startFailure = String(describing: error)
            do {
                try await fixture.stopAndCleanup()
            } catch {
                throw ModelFreeConversationError.startAndCleanupFailed(
                    startFailure,
                    String(describing: error),
                    fixture.workspaceURL.path
                )
            }
            throw error
        }
    }

    private init(
        thread: ChatThread,
        readFixtures: [ReadFixture],
        profile: ReadPassProfile,
        inMemoryStore: ChatStore?, runtimeOwners: DualModelRuntimeOwners?,
        appObservationPermissionCheck: (@MainActor () -> AppObservationPermissionPolicy.Missing)?
    ) throws {
        // Validate before constructing dependencies or creating any directory.
        let fixtureRoot = try Self.requiredWorkspaceRoot()
        self.thread = thread
        self.profile = profile
        self.readFixtures = readFixtures
        readCalls = readFixtures.map { fixture in
            MLXLMCommon.ToolCall(
                function: .init(name: "read_file", arguments: [
                    "path": .string(fixture.relativePath),
                    "start_line": .int(1),
                    "line_count": .int(fixture.lineCount),
                ]),
                id: UUID().uuidString
            )
        }
        missingReadCall = profile == .release173Topology ? MLXLMCommon.ToolCall(
            function: .init(name: "read_file", arguments: [
                "path": .string(Self.missingReadPath), "start_line": .int(1), "line_count": .int(1),
            ]),
            id: UUID().uuidString
        ) : nil
        streamProbe = ModelFreeHeldStreamProbe(
            readCalls: readCalls,
            narration: Self.preToolNarration,
            topologyNarrations: profile == .release173Topology ? Self.topologyNarrations : [],
            missingReadCall: missingReadCall
        )
        if let inMemoryStore, let storedContext = thread.modelContext {
            store = inMemoryStore
            context = storedContext
            container = storedContext.container
        } else {
            container = try TemporaryChatStore.makeContainer()
            context = SwiftData.ModelContext(container)
            store = try ChatStore(unavailableReason: "Model-free active conversation fixture")
        }
        context.autosaveEnabled = false
        controller = runtimeOwners?.primary.controller ?? ChatController(appObservationPermissionCheck: appObservationPermissionCheck)
        workspaceURL = fixtureRoot
            .appendingPathComponent("conversation-\(UUID().uuidString)", isDirectory: true)
        model = Self.syntheticModel(workspaceURL: workspaceURL)
        library = ModelLibrary(
            rootPaths: [],
            persistRootPaths: false,
            scanner: ModelFreeConversationCatalogScanner(model: model)
        )
        // Existing DEBUG metadata/stream seams bypass package probing/loading.
        // If a future path accidentally reaches either, fail instead of reading
        // a model package or allocating an inference runtime.
        let engine = LLMEngine(
            packageProbe: { _ in throw ModelFreeConversationError.unexpectedModelIO },
            modelLoader: { _ in throw ModelFreeConversationError.unexpectedModelIO }
        )
        runtime = runtimeOwners?.primary.runtime ?? RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        if let runtimeOwners { routing = ChatModelRouting(owners: runtimeOwners, store: store) }
        else { routing = nil }
    }

    private static func validateReadFixtures(_ fixtures: [ReadFixture]) throws {
        guard fixtures.isEmpty || fixtures.count == 2,
              Set(fixtures.map { $0.relativePath.lowercased() }).count == fixtures.count else {
            throw ModelFreeConversationError.invalidReadFixtures
        }
        let allowed = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
        for fixture in fixtures {
            let components = fixture.relativePath.split(separator: "/", omittingEmptySubsequences: false)
            guard !fixture.relativePath.isEmpty, fixture.relativePath.utf8.count <= 512,
                  components.count <= 8,
                  components.allSatisfy({
                      !$0.isEmpty && $0 != "." && $0 != ".." && !$0.hasPrefix(".")
                          && $0.utf8.count <= 128
                          && $0.unicodeScalars.allSatisfy(allowed.contains)
                  }),
                  components.last?.lowercased() != "package.swift",
                  !fixture.content.isEmpty, fixture.content.utf8.count <= 2048,
                  !fixture.content.contains("\u{0000}"), !fixture.content.contains("\r"),
                  fixture.content.hasSuffix("\n"), (1...64).contains(fixture.lineCount),
                  fixture.content.split(separator: "\n", omittingEmptySubsequences: false).count - 1 == fixture.lineCount else {
                throw ModelFreeConversationError.invalidReadFixtures
            }
        }
    }

    private static func requiredWorkspaceRoot() throws -> URL {
        guard let raw = ProcessInfo.processInfo.environment["LLMINI_NATIVE_DISCLOSURE_WORKSPACE_ROOT"],
              !raw.isEmpty, raw.hasPrefix("/") else {
            throw ModelFreeConversationError.invalidWorkspaceRoot
        }
        let repository = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .resolvingSymlinksInPath()
            .standardizedFileURL
        let expected = repository
            .appendingPathComponent(".local", isDirectory: true)
            .appendingPathComponent("fixtures", isDirectory: true)
            .resolvingSymlinksInPath()
            .standardizedFileURL
        let requested = URL(fileURLWithPath: raw, isDirectory: true)
            .resolvingSymlinksInPath()
            .standardizedFileURL
        let repositoryComponents = repository.pathComponents
        guard requested.path == expected.path,
              expected.pathComponents.count > repositoryComponents.count,
              Array(expected.pathComponents.prefix(repositoryComponents.count)) == repositoryComponents,
              let validated = try? WorkspaceRootValidator.validatedDirectoryURL(requested),
              validated.path == requested.path else {
            throw ModelFreeConversationError.invalidWorkspaceRoot
        }
        return validated
    }

    private func begin(prompt: String) async throws {
        // Revalidate at the creation boundary; a changed parent or symlink must
        // not redirect a delayed fixture start outside the repository.
        guard try Self.requiredWorkspaceRoot().path == workspaceURL.deletingLastPathComponent().path else {
            throw ModelFreeConversationError.invalidWorkspaceRoot
        }
        try FileManager.default.createDirectory(
            at: workspaceURL,
            withIntermediateDirectories: false,
            attributes: [.posixPermissions: 0o700]
        )
        createdWorkspace = true
        // Keep inode/device/birth identity for cleanup, not just a reusable path.
        workspaceBinding = try AgentRuntime.WorkspaceRootBinding.capture(path: workspaceURL.path)
        let workspacePolicy = WorkspacePathPolicy(rootURL: workspaceURL)
        for fixture in readFixtures {
            try workspacePolicy.createFileExclusively(
                at: fixture.relativePath,
                data: Data(fixture.content.utf8)
            )
            createdReadFiles.append(fixture)
        }
        thread.projectPath = workspaceBinding?.path
        thread.agentMode = true
        thread.councilEnabled = false
        thread.projectContextEnabled = true
        thread.workspaceAccessMode = .askEveryTime
        thread.agentInstructionsEnabled = false
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = false
        thread.isTemporaryStorage = true
        thread.kvCacheMode = .off
        // Use the public setting that also clears the legacy thinkingEnabled
        // flag, so mode normalization preserves the live fixture's Off.
        thread.reasoningStrength = .none
        if thread.modelContext == nil { context.insert(thread) }
        try context.save()

        // Exercise the existing catalog injection without asking the filesystem
        // scanner to visit even the disposable workspace or fake package path.
        await library.scan()
        guard hasReadySyntheticCatalog else {
            throw ModelFreeConversationError.catalogNotReady
        }
        if let routing {
            try routing.select(model, use: .single, for: thread)
            routing.installControllerAdmission(library: library)
        }
        engine._installLoadedMetadataForTesting(
            model,
            tokensPerSecond: 0,
            simulatesLoadedContainer: true
        )
        let probe = streamProbe
        engine._installMLXFullHistoryTestingRuntime { _, _, tools in
            let advertisesReadFile = tools.contains { spec in
                let function = spec["function"] as? [String: any Sendable]
                return function?["name"] as? String == "read_file"
            }
            return try await probe.makeStream(advertisesReadFile: advertisesReadFile)
        }
        guard controller.send(
            prompt: prompt,
            images: [],
            videos: [],
            docs: [],
            thread: thread,
            runtime: runtime
        ) else {
            throw ModelFreeConversationError.startRejected
        }

        for _ in 0..<500 {
            let counts = await probe.counts()
            if counts.started == expectedPassCount,
               counts.terminated == expectedPassCount - 1,
               counts.heldPass == expectedPassCount,
               controller.isGenerating(thread: thread),
               controller.isActive(thread: thread),
               controller.activity(for: thread) != nil,
               assistantMessage != nil,
               thread.runRecords.last?.runtimeState?
                   .toolCapabilityManifestPreparationStorage == .frozen {
                guard controller.pendingApproval == nil,
                      hasReadySyntheticCatalog,
                      thread.agentMode,
                      thread.reasoningStrength == .none,
                      !thread.thinkingEnabled,
                      thread.runRecords.count == 1,
                      thread.runRecords[0].status == .running,
                      engine._generationStreamStartCountForTesting == 0 else {
                    throw ModelFreeConversationError.unexpectedRuntimeState
                }
                try validateReadReadiness()
                try validateFixtureFilesUnchanged()
                if profile == .release173Topology {
                    topologyRunID = thread.runRecords[0].runtimeState?.id
                    topologyReadIdentities = thread.sortedMessages.filter(\.isTool).map(ObjectIdentifier.init)
                    topologyAssistantIdentities = thread.sortedMessages.filter { !$0.isUser && !$0.isTool }
                        .map(ObjectIdentifier.init)
                    try await requireRelease173TopologyHeldRun(afterTransition: false)
                    print("[DisclosureReproduction] TOPOLOGY PASS 3 READY: two real reads, 2/64, three assistant identities; missing-read release awaits explicit menu action. No command executed.")
                }
                return
            }
            if counts.started > expectedPassCount || counts.terminated >= expectedPassCount {
                throw ModelFreeConversationError.unexpectedRuntimeState
            }
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        throw ModelFreeConversationError.startTimedOut(
            thread.runRecords.last?.lastError ?? "No held stream and active presentation within 5 seconds"
        )
    }

    /// Validates actual provider/runtime evidence; never synthesizes tool cards
    /// or promotes the fake generator's assertions into successful read proof.
    private func validateReadReadiness(includesMissingRead: Bool = false, allowsStreaming: Bool = false) throws {
        let rows = thread.sortedMessages.filter(\.isTool)
        let snapshot = thread.runRecords.first?.runtimeState
        let expectedCount = readFixtures.count + (includesMissingRead ? 1 : 0)
        guard rows.count == expectedCount,
              let state = snapshot,
              state.toolHistory.count == expectedCount,
              state.contextState.exchanges.count == expectedCount,
              state.mutationReceipts.isEmpty,
              state.verificationReceipts.isEmpty,
              thread.fileCheckpoints.isEmpty else {
            throw readMismatch(
                "Counts: expected=\(expectedCount), rows=\(rows.count), "
                    + "statePresent=\(snapshot != nil), history=\(snapshot?.toolHistory.count ?? -1), "
                    + "exchanges=\(snapshot?.contextState.exchanges.count ?? -1), "
                    + "mutations=\(snapshot?.mutationReceipts.count ?? -1), "
                    + "verifications=\(snapshot?.verificationReceipts.count ?? -1), "
                    + "checkpoints=\(thread.fileCheckpoints.count)."
            )
        }
        guard !readFixtures.isEmpty else { return }
        for (index, fixture) in readFixtures.enumerated() {
            let expectedCall = AgentRuntime.ToolCall(readCalls[index])
            let candidate = state.contextState.exchanges.first(where: { $0.call.id == expectedCall.id })
            let history = state.toolHistory.filter { $0.callID == expectedCall.id }
            guard let exchange = candidate,
                  exchange.call == expectedCall,
                  let result = exchange.result,
                  result.callID == expectedCall.id, result.toolName == "read_file",
                  result.outcomeKindStorage == .succeeded,
                  result.providerWasInvokedStorage == true,
                  result.error == nil,
                  result.projectCommandReceiptStorage == nil,
                  history.count == 1,
                  history[0].callID == expectedCall.id,
                  history[0].toolName == "read_file",
                  history[0].outcomeKindStorage == .succeeded,
                  history[0].providerWasInvokedStorage == true,
                  history[0].error == nil,
                  history[0].projectCommandReceiptStorage == nil,
                  history[0] == result else {
                throw readMismatch(
                    "Read[\(index)] \(fixture.relativePath): expectedCallID=\(expectedCall.id), "
                        + "exchangePresent=\(candidate != nil), callMatches=\(candidate?.call == expectedCall), "
                        + "historyMatches=\(history.count), historyEqualsCanonical=\(history.first == candidate?.result). "
                        + "Canonical: \(resultFlags(candidate?.result)). "
                        + "History: \(resultFlags(history.first))."
                )
            }
            let expectedText = "[\(fixture.relativePath) · lines 1-\(fixture.lineCount)]\n"
                + AgentToolbox.numberedPage(fixture.content, startingAt: 1) + "\n[End of file]"
            // StateStore.record persists modelObservation in BOTH toolHistory
            // and the canonical exchange. Only the real UI card retains the
            // raw provider payload here. Project-process fallback metadata is
            // not command evidence for a read; exact tool names and nil command
            // receipts enforce that boundary instead.
            let expectedRaw = AgentRuntime.ToolResult(
                callID: expectedCall.id,
                toolName: "read_file",
                content: rows[index].content,
                error: nil,
                startedAt: result.startedAt,
                finishedAt: result.finishedAt,
                attempt: result.attempt,
                wasTruncated: false,
                outcomeKind: .succeeded,
                providerWasInvoked: true
            )
            let digest = AgentContextEngine.observationDigest(for: expectedRaw)
            let duplicate = state.toolHistory.prefix(index).suffix(8).contains {
                $0.toolName == "read_file" && $0.content.contains("digest=\(digest)")
            }
            let observation = duplicate
                ? "[tool-result ref=\(expectedCall.id.uuidString.lowercased()) status=completed digest=\(digest)]\n"
                    + "Duplicate unchanged observation omitted from durable task context."
                : AgentContextEngine.modelObservation(
                    for: expectedRaw,
                    maximumBytes: AgentContextEngine.maximumToolSummaryBytes
                )
            let expectedObservation = AgentToolbox.boundedUTF8(
                observation,
                maximumBytes: AgentRuntime.StateStore.maximumSnapshotToolResultBytes
            )
            let expectedTruncation = expectedObservation.utf8.count < expectedText.utf8.count
            guard result.content == expectedObservation,
                  history[0].content == expectedObservation,
                  result.wasTruncated == expectedTruncation,
                  history[0].wasTruncated == expectedTruncation,
                  rows[index].toolName == "read_file",
                  rows[index].toolOutcomeKind == .succeeded,
                  rows[index].content == expectedText else {
                throw readMismatch(
                    "Read[\(index)] \(fixture.relativePath): canonicalSummaryMatches=\(result.content == expectedObservation), "
                        + "historySummaryMatches=\(history[0].content == expectedObservation), "
                        + "expectedTruncation=\(expectedTruncation), canonicalTruncated=\(result.wasTruncated), "
                        + "historyTruncated=\(history[0].wasTruncated), rowName=\(String(describing: rows[index].toolName)), "
                        + "rowOutcome=\(String(describing: rows[index].toolOutcomeKind)).\n"
                        + diagnosticPayload("expectedRaw", expectedText)
                        + diagnosticPayload("actualUI", rows[index].content)
                        + diagnosticPayload("expectedSummary", expectedObservation)
                        + diagnosticPayload("actualCanonical", result.content)
                        + diagnosticPayload("actualHistory", history[0].content)
                )
            }
        }
        if includesMissingRead {
            try validateMissingRead(in: state, rows: rows)
        }
        let assistants = thread.sortedMessages.filter { !$0.isUser && !$0.isTool }
        if profile == .release173Topology {
            let count = includesMissingRead ? 4 : 3
            guard assistants.count == count,
                  Set(assistants.map(ObjectIdentifier.init)).count == count,
                  assistants[0].content == Self.topologyNarrations[0],
                  assistants[1].content == Self.topologyNarrations[1],
                  assistants[0].timestamp < rows[0].timestamp,
                  assistants[1].timestamp > rows[0].timestamp,
                  assistants[1].timestamp < rows[1].timestamp,
                  assistants[2].timestamp > rows[1].timestamp,
                  assistantMessage === assistants.last,
                  allowsStreaming || assistants[count - 1].content.isEmpty else {
                throw ModelFreeConversationError.responseSegmentMissing
            }
            if includesMissingRead {
                guard assistants[2].content == Self.topologyNarrations[2],
                      assistants[2].timestamp < rows[2].timestamp,
                      assistants[3].timestamp > rows[2].timestamp else {
                    throw ModelFreeConversationError.responseSegmentMissing
                }
            }
            return
        }
        guard assistants.count == 2,
              assistants[0] !== assistants[1],
              assistants[0].content == Self.preToolNarration,
              assistants[1].content.isEmpty,
              assistants[0].timestamp < rows[0].timestamp,
              assistants[1].timestamp > rows[1].timestamp,
              assistantMessage === assistants[1] else {
            throw ModelFreeConversationError.responseSegmentMissing
        }
    }

    /// Diagnostics contain only this disposable fixture's data, never a user
    /// conversation. Bound each displayed payload and the complete reason.
    private func readMismatch(_ reason: String) -> ModelFreeConversationError {
        .readEvidenceMismatch(AgentToolbox.boundedUTF8(reason, maximumBytes: 4 * 1_024))
    }

    private func diagnosticPayload(_ label: String, _ value: String) -> String {
        let escaped = AgentToolbox.boundedUTF8(String(reflecting: value), maximumBytes: 600)
        return "\(label) bytes=\(value.utf8.count): \(escaped)\n"
    }

    private func resultFlags(_ result: AgentRuntime.ToolResult?) -> String {
        guard let result else { return "missing" }
        return "callID=\(result.callID), name=\(result.toolName), "
            + "outcome=\(String(describing: result.outcomeKindStorage)), "
            + "provider=\(String(describing: result.providerWasInvokedStorage)), "
            + "error=\(String(describing: result.error)), truncated=\(result.wasTruncated), "
            + "commandReceipt=\(result.projectCommandReceiptStorage != nil), "
            + "processFallback=\(String(describing: result.processMayHaveStartedStorage))"
    }

    private func validateFixtureFilesUnchanged() throws {
        let policy = WorkspacePathPolicy(rootURL: workspaceURL)
        for fixture in createdReadFiles {
            let snapshot = try policy.readFile(at: fixture.relativePath, maximumBytes: 2048)
            guard !snapshot.isTruncated, snapshot.data == Data(fixture.content.utf8) else {
                throw ModelFreeConversationError.fixtureInputChanged(fixture.relativePath)
            }
        }
        if profile == .release173Topology {
            do {
                _ = try policy.fileIdentity(at: Self.missingReadPath)
            } catch WorkspacePathPolicyError.pathDoesNotExist(let path) where path == Self.missingReadPath {
                return
            }
            throw ModelFreeConversationError.fixtureInputChanged(Self.missingReadPath)
        }
    }

    private func validateMissingRead(in state: AgentRuntime.AgentState, rows: [StoredMessage]) throws {
        guard profile == .release173Topology, let missingReadCall, rows.count == 3 else {
            throw readMismatch("Missing-read topology was not declared or has an unexpected row count.")
        }
        let call = AgentRuntime.ToolCall(missingReadCall)
        let exchange = state.contextState.exchanges.first { $0.call.id == call.id }
        let history = state.toolHistory.filter { $0.callID == call.id }
        let expectedRawText = "Error reading \(Self.missingReadPath): "
            + WorkspacePathPolicyError.pathDoesNotExist(Self.missingReadPath).localizedDescription
        guard exchange?.call == call,
              let result = exchange?.result,
              result.callID == call.id, result.toolName == "read_file",
              result.outcomeKindStorage == .failed, result.error == .pathNotFound,
              result.providerWasInvokedStorage == true,
              result.projectCommandReceiptStorage == nil,
              history == [result],
              rows[2].toolName == "read_file", rows[2].toolOutcomeKind == .failed,
              rows[2].content == expectedRawText else {
            throw readMismatch(
                "Declared missing read: callMatches=\(exchange?.call == call), historyCount=\(history.count), "
                    + "canonical=\(resultFlags(exchange?.result)); "
                    + diagnosticPayload("expectedMissingRaw", expectedRawText)
                    + diagnosticPayload("actualMissingUI", rows[2].content)
            )
        }
        let raw = AgentRuntime.ToolResult(
            callID: call.id, toolName: "read_file", content: rows[2].content,
            error: .pathNotFound, startedAt: result.startedAt, finishedAt: result.finishedAt,
            attempt: result.attempt, wasTruncated: false,
            outcomeKind: .failed, providerWasInvoked: true
        )
        let expected = AgentToolbox.boundedUTF8(
            AgentContextEngine.modelObservation(for: raw, maximumBytes: AgentContextEngine.maximumToolSummaryBytes),
            maximumBytes: AgentRuntime.StateStore.maximumSnapshotToolResultBytes
        )
        guard result.content == expected,
              result.wasTruncated == (expected.utf8.count < expectedRawText.utf8.count) else {
            throw readMismatch(diagnosticPayload("expectedMissingSummary", expected)
                + diagnosticPayload("actualMissingSummary", result.content))
        }
    }

    /// The four-pass profile's public liveness/evidence check. The third tool
    /// is an intentionally failed read, never a command or real test failure.
    func requireRelease173TopologyHeldRun(afterTransition: Bool, allowsStreaming: Bool = false) async throws {
        let pass = afterTransition ? 4 : 3
        let count = afterTransition ? 3 : 2
        let counts = await streamProbe.counts()
        guard profile == .release173Topology, !cleanedUp,
              counts.started == pass, counts.terminated == pass - 1, counts.heldPass == pass,
              thread.runRecords.count == 1, thread.runRecords[0].status == .running,
              let state = thread.runRecords[0].runtimeState, state.id == topologyRunID,
              state.currentStep == count,
              state.toolCapabilityManifestPreparationStorage == .frozen,
              controller.isActive(thread: thread), controller.isGenerating(thread: thread),
              controller.activity(for: thread)?.step == count,
              controller.pendingApproval == nil,
              hasReadySyntheticCatalog, thread.agentMode,
              thread.reasoningStrength == .none, !thread.thinkingEnabled,
              engine._generationStreamStartCountForTesting == 0 else {
            throw ModelFreeConversationError.unexpectedRuntimeState
        }
        let rows = thread.sortedMessages.filter(\.isTool)
        let assistants = thread.sortedMessages.filter { !$0.isUser && !$0.isTool }
        guard Array(rows.prefix(2).map(ObjectIdentifier.init)) == topologyReadIdentities,
              Array(assistants.prefix(3).map(ObjectIdentifier.init)) == topologyAssistantIdentities else {
            throw ModelFreeConversationError.responseSegmentMissing
        }
        try validateReadReadiness(includesMissingRead: afterTransition, allowsStreaming: allowsStreaming)
        if allowsStreaming, let held = assistants.last?.content {
            let chunkCount = held.utf8.count / 10
            guard chunkCount <= 600, held == String(repeating: " synthetic", count: chunkCount) else {
                throw readMismatch("Held pass contains text other than the bounded synthetic chunks.")
            }
        }
        try validateFixtureFilesUnchanged()
    }

    /// Called once by the explicit native probe menu, after first disclosure.
    /// The owned pass-3 continuation, not direct StoredMessage edits, drives the
    /// real failed-read dispatch and beginAgentResponseSegment transition.
    func releaseMissingReadAndStartSyntheticStreaming() async throws {
        guard !topologyTransitionStarted else { throw ModelFreeConversationError.unexpectedRuntimeState }
        try await requireRelease173TopologyHeldRun(afterTransition: false)
        topologyTransitionStarted = true
        print("[DisclosureReproduction] TOPOLOGY TRANSITION: releasing held pass 3 with one intentionally missing read; no process command or approval.")
        try await streamProbe.releaseMissingRead()
        for _ in 0..<500 {
            try Task.checkCancellation()
            let counts = await streamProbe.counts()
            if counts.started == 4, counts.terminated == 3, counts.heldPass == 4 {
                try await requireRelease173TopologyHeldRun(afterTransition: true)
                topologyTransitionCompleted = true
                print("[DisclosureReproduction] TOPOLOGY PASS 4 READY: two successful reads + one expected missing read, 3/64, four preserved assistant identities; starting artificial chunks. No command executed.")
                try await startSyntheticStreaming()
                return
            }
            guard counts.started <= 4, counts.terminated < 4 else {
                throw ModelFreeConversationError.unexpectedRuntimeState
            }
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        throw ModelFreeConversationError.startTimedOut("Pass 4 did not become held within 5 seconds after explicit missing-read release")
    }

    /// Opt-in once: at most 600 ten-byte .chunk events, spaced by 100 ms, inside
    /// a 60-second monotonic window. Reaches ChatController's real stream drain;
    /// never assigns assistant content directly, emits tools or finishes the run.
    func startSyntheticStreaming(intervalNanoseconds: UInt64 = 100_000_000, chunks: Int = 600) async throws {
        guard !cleanedUp,
              controller.isActive(thread: thread),
              controller.isGenerating(thread: thread),
              controller.pendingApproval == nil,
              engine._generationStreamStartCountForTesting == 0 else {
            throw ModelFreeConversationError.unexpectedRuntimeState
        }
        try await streamProbe.startSyntheticStreaming(intervalNanoseconds: intervalNanoseconds, chunks: chunks)
    }

    private static func syntheticModel(workspaceURL: URL) -> DiscoveredModel {
        DiscoveredModel(
            name: "Synthetic held MLX stream — no model weights",
            inspection: ModelPackageInspection(
                canonicalURL: workspaceURL.appendingPathComponent("nonexistent-model", isDirectory: true),
                format: .mlxSafetensors,
                architecture: "qwen3_5",
                kind: .llm,
                capabilities: ModelCapabilities(
                    contextWindow: 32_768,
                    toolCalling: .declared,
                    thinkingControl: .declared
                ),
                weightLayout: .single("model.safetensors"),
                sizeBytes: 1,
                incompatibilities: [],
                preOpensThinking: false,
                directEntryCount: 1,
                isModelPackage: true
            )
        )
    }

    /// Idempotent after success. Never removes the workspace while the owned
    /// run, approval, cleanup or generator remains active/unknown. A replaced
    /// directory is retained even if it now occupies the test's UUID path.
    func stopAndCleanup() async throws {
        guard !cleanedUp else { return }
        await streamProbe.stopSyntheticStreamingAndWait()
        await controller.stopAndWait(using: runtime)
        // Match the real ownership boundary, not only controller.isActive: its
        // cleanup can clear that flag before the supervisor publishes .idle.
        for _ in 0..<500 {
            if !controller.isActive(thread: thread),
               runtime.runSupervisor.state == .idle,
               !runtime.runtimeOperationActive { break }
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        guard !controller.isActive(thread: thread),
              runtime.runSupervisor.state == .idle,
              !runtime.runtimeOperationActive,
              controller.pendingApproval == nil else {
            throw ModelFreeConversationError.cleanupNotJoined(workspaceURL.path)
        }
        await engine.unload()
        for _ in 0..<100 {
            let counts = await streamProbe.counts()
            if counts.started == counts.terminated { break }
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        let counts = await streamProbe.counts()
        guard counts.started == counts.terminated,
              counts.producerJoined,
              !engine.isModelLoaded,
              engine._generationStreamStartCountForTesting == 0 else {
            throw ModelFreeConversationError.cleanupNotJoined(workspaceURL.path)
        }
        if createdWorkspace {
            guard let expected = workspaceBinding,
                  (try? AgentRuntime.WorkspaceRootBinding.capture(path: workspaceURL.path)) == expected else {
                throw ModelFreeConversationError.workspaceIdentityChanged(workspaceURL.path)
            }
            try validateFixtureFilesUnchanged()
            try FileManager.default.removeItem(at: workspaceURL)
        }
        cleanedUp = true
    }
}

private actor ModelFreeHeldStreamProbe {
    private typealias Continuation = AsyncThrowingStream<MLXLMCommon.Generation, Error>.Continuation
    private let readCalls: [MLXLMCommon.ToolCall]
    private let narration: String
    private let topologyNarrations: [String]
    private let missingReadCall: MLXLMCommon.ToolCall?
    private let maximumPasses: Int
    private var startedPasses: Set<Int> = []
    private var terminatedPasses: Set<Int> = []
    private var continuations: [Int: Continuation] = [:]
    private var heldPass: Int?
    private var releasedReadPass = false
    private var releasedMissingRead = false
    private var producer: Task<Void, Never>?
    private var hasStartedStreaming = false
    private var isStopping = false

    init(readCalls: [MLXLMCommon.ToolCall], narration: String,
         topologyNarrations: [String] = [], missingReadCall: MLXLMCommon.ToolCall? = nil) {
        self.readCalls = readCalls
        self.narration = narration
        self.topologyNarrations = topologyNarrations
        self.missingReadCall = missingReadCall
        maximumPasses = missingReadCall == nil ? (readCalls.isEmpty ? 1 : 2) : 4
    }

    func makeStream(advertisesReadFile: Bool) throws -> AsyncThrowingStream<MLXLMCommon.Generation, Error> {
        guard !isStopping, startedPasses.count < maximumPasses else {
            throw ModelFreeConversationError.unexpectedRuntimeState
        }
        let passID = startedPasses.count + 1
        if missingReadCall != nil {
            guard readCalls.count == 2, topologyNarrations.count == 3,
                  advertisesReadFile,
                  passID < 4 || releasedMissingRead else {
                throw ModelFreeConversationError.unexpectedRuntimeState
            }
        } else if !readCalls.isEmpty {
            guard readCalls.count == 2,
                  (passID == 1 ? advertisesReadFile : releasedReadPass) else {
                throw ModelFreeConversationError.unexpectedRuntimeState
            }
        }
        let pair = AsyncThrowingStream<MLXLMCommon.Generation, Error>.makeStream(
            bufferingPolicy: .bufferingOldest(600)
        )
        startedPasses.insert(passID)
        continuations[passID] = pair.continuation
        pair.continuation.onTermination = { _ in
            Task { await self.terminated(passID: passID) }
        }
        if missingReadCall != nil, passID <= 2 {
            pair.continuation.yield(.chunk(topologyNarrations[passID - 1]))
            pair.continuation.yield(.toolCall(readCalls[passID - 1]))
            pair.continuation.finish()
        } else if missingReadCall == nil, passID == 1, !readCalls.isEmpty {
            // Nonempty narration is essential: beginAgentResponseSegment then
            // creates a DISTINCT assistant instead of retimestamping an empty
            // placeholder. Real dispatch runs only after this pass finishes.
            pair.continuation.yield(.chunk(narration))
            for call in readCalls { pair.continuation.yield(.toolCall(call)) }
            releasedReadPass = true
            pair.continuation.finish()
        } else {
            heldPass = passID
        }
        return pair.stream
    }

    func releaseMissingRead() throws {
        guard !isStopping, !releasedMissingRead, !hasStartedStreaming,
              startedPasses.count == 3, heldPass == 3,
              !terminatedPasses.contains(3), let continuation = continuations[3],
              let missingReadCall, topologyNarrations.count == 3 else {
            throw ModelFreeConversationError.unexpectedRuntimeState
        }
        try Task.checkCancellation()
        releasedMissingRead = true
        continuation.yield(.chunk(topologyNarrations[2]))
        continuation.yield(.toolCall(missingReadCall))
        continuation.finish()
    }

    private func terminated(passID: Int) {
        guard startedPasses.contains(passID), terminatedPasses.insert(passID).inserted else { return }
        // A delayed pass-1 callback can remove ONLY pass 1. It must never clear
        // the live second continuation or cancel that pass's synthetic producer.
        continuations[passID] = nil
        if heldPass == passID {
            heldPass = nil
            producer?.cancel()
        }
    }

    func startSyntheticStreaming(intervalNanoseconds: UInt64 = 100_000_000, chunks: Int = 600) throws {
        guard intervalNanoseconds >= 10_000_000, chunks > 0, chunks <= 1_000,
              Double(intervalNanoseconds) * Double(chunks) <= 60_000_000_000,
              startedPasses.count == maximumPasses,
              heldPass == maximumPasses, continuations[maximumPasses] != nil,
              !terminatedPasses.contains(maximumPasses),
              !hasStartedStreaming, !isStopping, producer == nil else {
            throw ModelFreeConversationError.unexpectedRuntimeState
        }
        hasStartedStreaming = true
        producer = Task { [weak self] in
            let clock = ContinuousClock()
            let deadline = clock.now.advanced(by: .seconds(60))
            for _ in 0..<chunks {
                do { try await Task.sleep(nanoseconds: intervalNanoseconds) }
                catch { return }
                guard !Task.isCancelled, clock.now < deadline,
                      await self?.emitSyntheticChunk() == true else { return }
            }
            // Exhaustion only stops artificial production, not the held stream.
        }
    }

    private func emitSyntheticChunk() -> Bool {
        guard !isStopping, let passID = heldPass, passID == maximumPasses,
              !terminatedPasses.contains(passID), let continuation = continuations[passID] else { return false }
        switch continuation.yield(.chunk(" synthetic")) {
        case .enqueued: return true
        case .dropped, .terminated: return false
        @unknown default: return false
        }
    }

    func stopSyntheticStreamingAndWait() async {
        isStopping = true
        let ownedProducer = producer
        ownedProducer?.cancel()
        await ownedProducer?.value
        producer = nil
    }

    func counts() -> (started: Int, terminated: Int, heldPass: Int?, producerJoined: Bool) {
        (startedPasses.count, terminatedPasses.count, heldPass, producer == nil)
    }
}

/// Deterministic one-entry catalog. Nonempty roots are rejected before any
/// model/path inspection; there is deliberately no filesystem fallback.
private struct ModelFreeConversationCatalogScanner: ModelCatalogScanning {
    let model: DiscoveredModel

    func scan(roots: [URL]) async throws -> ModelCatalogSnapshot {
        try Task.checkCancellation()
        guard roots.isEmpty else {
            throw ModelFreeConversationError.unexpectedCatalogRoots
        }
        return ModelCatalogSnapshot(models: [model])
    }
}

private enum ModelFreeConversationError: Error, CustomStringConvertible {
    case invalidThread
    case invalidWorkspaceRoot
    case invalidReadFixtures
    case readEvidenceMismatch(String)
    case responseSegmentMissing
    case fixtureInputChanged(String)
    case unexpectedModelIO
    case unexpectedCatalogRoots
    case catalogNotReady
    case startRejected
    case unexpectedRuntimeState
    case startTimedOut(String)
    case cleanupNotJoined(String)
    case workspaceIdentityChanged(String)
    case startAndCleanupFailed(String, String, String)

    var description: String {
        switch self {
        case .invalidThread:
            return "A fresh thread with no messages, runs, path or bookmark is required; an owned thread additionally requires explicit same-store temporary admission and verified in-memory configurations."
        case .invalidWorkspaceRoot:
            return "LLMINI_NATIVE_DISCLOSURE_WORKSPACE_ROOT must select the existing canonical repository .local/fixtures directory without a symlink escape. No directory was created."
        case .invalidReadFixtures:
            return "Use zero inputs or exactly two distinct relative fixture paths, each with at most 2048 UTF-8 bytes and 1–64 LF-terminated lines matching lineCount; hidden paths and Package.swift are not allowed."
        case .readEvidenceMismatch(let reason):
            return "Expected only the declared successful provider-invoked read_file exchanges, exact raw UI payloads and normalized durable observations, without mutation or command evidence. \(reason)"
        case .responseSegmentMissing:
            return "The real tool pass did not preserve its narration and create a distinct held assistant after both reads."
        case .fixtureInputChanged(let path):
            return "A fixture input changed; workspace retained for diagnosis: \(path)."
        case .unexpectedModelIO:
            return "The model-free fixture unexpectedly attempted model-package I/O."
        case .unexpectedCatalogRoots:
            return "The RAM-only model catalog rejects nonempty filesystem roots."
        case .catalogNotReady:
            return "The RAM-only catalog did not publish exactly the synthetic loaded model."
        case .startRejected:
            return "The real Agent controller rejected the model-free fixture run."
        case .unexpectedRuntimeState:
            return "Unexpected DEBUG pass/producer state, active Agent presentation or native generation; only the declared held/read fixture sequence is permitted."
        case .startTimedOut(let detail):
            return "Model-free active conversation did not start: \(detail)"
        case .cleanupNotJoined(let path):
            return "Model-free run cleanup has not fully joined; workspace retained at \(path)."
        case .workspaceIdentityChanged(let path):
            return "Test workspace identity is unavailable or changed; refusing removal at \(path)."
        case .startAndCleanupFailed(let start, let cleanup, let path):
            return "Start failed: \(start). Cleanup failed: \(cleanup). Retained workspace: \(path)."
        }
    }
}
