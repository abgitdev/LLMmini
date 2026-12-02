import SwiftUI
import SwiftData
import AppKit

enum AppWindowLayoutPolicy {
    static let minimumWidth: CGFloat = 560
    static let minimumHeight: CGFloat = 600
    static let defaultWidth: CGFloat = 1_440
    static let defaultHeight: CGFloat = 900
}

enum LLMiniExternalLinks {
    static let github = URL(string: "https://github.com/abgitdev/LLMmini")!
    static let koFi = URL(string: "https://ko-fi.com/abgitdev")!
}

/// Hosted tests must not open user stores or start application services.
/// Debug and explicit acceptance builds can isolate before XCTest loads.
/// Distribution Release ignores environment flags and recognizes only a loaded
/// XCTest runtime, which is never linked into a distribution bundle.
enum AppLaunchPolicy {
    #if DEBUG || LLMINI_RELEASE_ACCEPTANCE
    static let testHostEnvironmentKey = "LLMINI_TEST_HOST"
    #endif

    static func isIsolatedTestHost(environment: [String: String]) -> Bool {
        #if DEBUG || LLMINI_RELEASE_ACCEPTANCE
        if environment[testHostEnvironmentKey] == "1" { return true }
        return [
            "XCTestConfigurationFilePath",
            "XCTestBundlePath",
            "XCTestSessionIdentifier",
            "XCInjectBundle",
        ].contains { !(environment[$0] ?? "").isEmpty }
        #else
        NSClassFromString("XCTestCase") != nil
        #endif
    }

    /// Permission entry points also guard after XCTest attaches to the host.
    static func suppressesPermissionRequests(environment: [String: String] = ProcessInfo.processInfo.environment) -> Bool {
        isIsolatedTestHost(environment: environment) || NSClassFromString("XCTestCase") != nil
    }

    #if DEBUG || LLMINI_RELEASE_ACCEPTANCE
    enum TestIsolationError: Error { case emptyProfile }

    /// The host installs its own sandbox before constructing application
    /// services, because a test launcher may cross a LaunchServices boundary.
    static func testIsolationProfile(environment: [String: String],
        readProfile: (String) throws -> String) throws -> String? {
        guard isIsolatedTestHost(environment: environment),
              environment["LLMINI_TEST_PREF_ISOLATION"] == "1" else { return nil }
        if let path = environment["LLMINI_TEST_FS_SANDBOX_PROFILE"], !path.isEmpty {
            let profile = try readProfile(path)
            guard !profile.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw TestIsolationError.emptyProfile
            }
            return profile
        }
        return "(version 1)(allow default)(deny user-preference-read)(deny user-preference-write)(deny mach-lookup (global-name \"com.apple.cfprefsd.agent\") (local-name \"com.apple.cfprefsd.agent\") (global-name \"com.apple.cfprefsd.daemon\") (local-name \"com.apple.cfprefsd.daemon\"))"
    }
    #endif

    /// Keep the factory lazy: merely constructing App must not initialize any
    /// production dependency before test-host admission has been decided.
    @MainActor
    static func makeProductionServicesIfAllowed<Services>(
        environment: [String: String],
        factory: () -> Services
    ) -> Services? {
        guard !isIsolatedTestHost(environment: environment) else { return nil }
        return factory()
    }
}

struct AppStartupFailure: LocalizedError {
    let primaryReason: String
    let fallbackReason: String?

    init(primaryReason: String, fallbackReason: String? = nil) {
        self.primaryReason = ChatContentPolicy.boundedFragment(primaryReason, maximumBytes: 4096).value
        self.fallbackReason = fallbackReason.map { ChatContentPolicy.boundedFragment($0, maximumBytes: 4096).value }
    }

    var errorDescription: String? {
        [primaryReason, fallbackReason].compactMap { $0 }.joined(separator: "\n")
    }
}

enum AppChatStoreOpening {
    @MainActor
    static func open<Store>(primary: () throws -> Store, fallback: (String) throws -> Store) throws -> Store {
        do { return try primary() }
        catch {
            let reason = "Unable to open the local LLMmini chat store: \(error.localizedDescription)"
            do { return try fallback(reason) }
            catch { throw AppStartupFailure(primaryReason: reason, fallbackReason: error.localizedDescription) }
        }
    }
}

struct AppStartupFailureView: View {
    let failure: AppStartupFailure
    var quit: () -> Void = {
        if let delegate = ApplicationDelegate.current { _ = delegate.requestQuit(.menu) }
        else { NSApplication.shared.terminate(nil) }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("LLMmini could not start")
                .font(.title2.weight(.semibold))
            Text("The chat store is unavailable. Close the app and review the error details before trying again.")
                .fixedSize(horizontal: false, vertical: true)
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    Text(failure.primaryReason)
                    if let reason = failure.fallbackReason { Text(reason) }
                }
                .font(.system(.body, design: .monospaced))
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(maxHeight: 260)
            HStack {
                Spacer()
                Button("Quit LLMmini", action: quit)
                    .keyboardShortcut(.defaultAction)
            }
        }
        .padding(28)
        .frame(minWidth: 500, idealWidth: 620, maxWidth: 760, minHeight: 280)
        .accessibilityIdentifier("app.startupFailure")
    }
}

@MainActor
private final class AppRuntimeAvailability {
    weak var primary: RuntimeCoordinator?
    weak var secondary: RuntimeCoordinator?
    weak var owners: DualModelRuntimeOwners?
    var isBusy: Bool { owners?.anyRuntimeOperationActive ?? (primary?.runtimeOperationActive == true || secondary?.runtimeOperationActive == true) }
}

@MainActor
private final class ProductionAppServices {
    let updateStartupGate: AppUpdateStartupGate?
    let updates: AppUpdates?
    private var updateInstaller: AppUpdateInstaller?
    let introduction: AppIntroduction
    let library: ModelLibrary
    let runtime: RuntimeCoordinator
    let skillLibrary: AppSkillLibrary
    let personaLibrary: AppPersonaLibrary
    let chatController: ChatController
    let chatStore: ChatStore
    let runtimeOwners: DualModelRuntimeOwners?
    let modelRouting: ChatModelRouting?
    let modelComparisonUnavailableReason: String?
    let knowledgeApplication: KnowledgeApplicationCoordinator?
    let knowledgeUnavailableReason: String?
    private(set) var scheduledTasks: ScheduledTaskCoordinator?

    init() throws {
        // Classify the untouched profile before journal/store setup creates
        // the application directory used as evidence of an existing install.
        introduction = AppIntroduction.live()
        let processJournal = try LocalChatStore.defaultStoreURL().deletingLastPathComponent()
            .appendingPathComponent(TerminalBackgroundProcesses.journalName)
        let processes = TerminalBackgroundProcesses.shared
        guard processes.recover(at: processJournal) else { throw GitChildControl.CleanupFailure() }
        processes.installCrashReaper()
        let mcpProjectSettings = MCPProjectSettings(defaults: .standard, registry: MCPAppRegistry(storage: MCPAppRegistry.storageURL))
        LocalLifecycleJournal.shared.record(.appLaunched)
        PrivacyLifecycle.prepareForLaunch()
        ChatDefaults.removeObsoleteSamplingPreferences()
        Task.detached(priority: .utility) {
            AgentPromptCacheStore.shared.pruneExpired()
            AgentAttachmentStore.shared.pruneExpired()
        }
        chatStore = try AppChatStoreOpening.open(primary: { try ChatStore() },
            fallback: { try ChatStore(unavailableReason: $0) })
        // D3: a fixed reasoning limit becomes each chat's level, once, before
        // any chat is shown. A test host never migrates: its tests call the
        // migration on their own stores and defaults.
        if !AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment) {
            chatStore.migrateThinkingLimitIfNeeded()
        }
        library = ModelLibrary()
        let availability = AppRuntimeAvailability()
        let skills = AppSkillLibrary()
        let personas = AppPersonaLibrary(mutationAllowed: { [availability] in !availability.isBusy })
        skillLibrary = skills
        personaLibrary = personas
        do {
            let owners = try DualModelRuntimeOwners(store: chatStore, appSkillLibrary: skills, appPersonaLibrary: personas,
                sharedMemoryStore: PersistentMemoryStore(), mcpProjectSettings: mcpProjectSettings)
            owners.startResourceMonitoring()
            runtimeOwners = owners
            runtime = owners.primary.runtime
            chatController = owners.primary.controller
            let routing = ChatModelRouting(owners: owners, store: chatStore)
            routing.restoreRoutes()
            routing.installControllerAdmission(library: library)
            modelRouting = routing
            modelComparisonUnavailableReason = nil
            do {
                knowledgeApplication = try KnowledgeApplicationCoordinator(store: chatStore,
                    owners: owners, routing: routing, library: library,
                    localDirectory: chatStore.makeKnowledgeOwnedDirectory())
                knowledgeUnavailableReason = nil
            } catch {
                knowledgeApplication = nil
                knowledgeUnavailableReason = "Knowledge is unavailable: \(error.localizedDescription)"
            }
            availability.owners = owners
            ApplicationDelegate.workInProgress = { [weak owners] in
                guard let owners else { return false }
                return owners.primary.controller.isGenerating || owners.secondary.controller.isGenerating
            }
            availability.primary = owners.primary.runtime
            availability.secondary = owners.secondary.runtime
        } catch {
            // A missing shared-memory profile cannot disable existing single-model chat.
            // No native model has been loaded by owner assembly.
            runtimeOwners = nil
            modelRouting = nil
            knowledgeApplication = nil
            knowledgeUnavailableReason = "Knowledge needs shared model memory admission."
            modelComparisonUnavailableReason = "Model comparison is unavailable: \(error.localizedDescription)"
            let fallback = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor(), mcpProjectSettings: mcpProjectSettings)
            fallback.resources.startSystemMonitoring(needsMemoryPressureSource: true)
            fallback.systemMemoryPressure = { [weak fallback] in fallback?.resources.fallbackMemoryPressure ?? false }
            fallback.chatAccess = chatStore.persistence
            fallback.bindStructuredMemory(to: chatStore)
            runtime = fallback
            chatController = ChatController(appSkillLibrary: skills, appPersonaLibrary: personas,
                persistence: chatStore.persistence)
            chatController.modelRouting = .init(authorize: { thread, _, queued, _, _ in
                thread.modelChoiceData == nil
                    && queued?.modelChoiceRevision == nil && queued?.modelIdentifier == nil
            },
                prepareResume: { thread, _, _ in thread.modelChoiceData == nil }, queueChoice: { thread in
                    guard thread.modelChoiceData == nil else { throw ChatModelRoutingError.staleRoute }
                    return nil
                })
            availability.primary = fallback
        }
        scheduledTasks = Self.makeScheduledTasks(
            store: chatStore, library: library, runtime: runtime,
            controller: chatController, owners: runtimeOwners, routing: modelRouting,
            knowledge: knowledgeApplication
        )
        if CommandLine.arguments.contains("--update-ack") {
            let lanes = runtimeOwners.map { [($0.primary.controller, $0.primary.runtime), ($0.secondary.controller, $0.secondary.runtime)] }
                ?? [(chatController, runtime)]
            let store = chatStore
            updateStartupGate = AppUpdateStartupGate(lease: AppUpdateWorkLease.blockAdmission(lanes: lanes,
                scheduler: scheduledTasks, knowledge: knowledgeApplication), usable: { store.persistenceError == nil })
        } else { updateStartupGate = nil }
        if let configuration = try? AppUpdateConfiguration.live() {
            let updates = AppUpdates(configuration: configuration, defaults: .standard)
            self.updates = updates
            let owners = runtimeOwners, scheduler = scheduledTasks, knowledge = knowledgeApplication
            let lanes = owners.map { [($0.primary.controller, $0.primary.runtime), ($0.secondary.controller, $0.secondary.runtime)] }
                ?? [(chatController, runtime)]
            let installer = AppUpdateInstaller(configuration: configuration, prepare: {
                try await AppUpdateWorkLease.acquire(lanes: lanes, scheduler: scheduler, knowledge: knowledge, owners: owners)
            })
            updates.hasActiveWork = { lanes.contains { $0.0.isGenerating || $0.1.runtimeOperationActive || $0.1.runSupervisor.hasActiveRun }
                || knowledge?.busy == true }
            updates.installation = { try await installer.install($0) }
            installer.prepared = { [weak updates] in updates?.reportInstallationStarted() }
            installer.handoffFailed = { [weak updates] in updates?.reportHandoffFailure() }
            updateInstaller = installer
        } else { updates = nil }

    }

    /// Scheduled runs use the same lane, model and load checks as Load & Send.
    private static func makeScheduledTasks(
        store: ChatStore,
        library: ModelLibrary,
        runtime: RuntimeCoordinator,
        controller: ChatController,
        owners: DualModelRuntimeOwners?,
        routing: ChatModelRouting?,
        knowledge: KnowledgeApplicationCoordinator?
    ) -> ScheduledTaskCoordinator {
        var environment: ScheduledTaskCoordinator.Environment
        if let routing {
            environment = .init(
                lane: { thread in
                    guard let stamp = try? routing.route(for: thread, library: library),
                          let owned = try? routing.lane(for: stamp) else { return nil }
                    return .init(runtime: owned.runtime, controller: owned.controller)
                },
                model: { thread in try? routing.model(for: thread, library: library) },
                validateLoading: { thread in
                    let stamp = try routing.route(for: thread, library: library)
                    try routing.validateLoading(stamp, thread: thread, library: library)
                },
                validateLoaded: { thread in
                    let stamp = try routing.route(for: thread, library: library)
                    try routing.validateLoaded(stamp, thread: thread, library: library)
                },
                publishRoutes: { routing.restoreRoutes() },
                beginPreparation: { library.beginComposerPreparation(for: $0) },
                endPreparation: { library.endComposerPreparation(for: $0) },
                modelForChoice: { choice in
                    library.models.first {
                        $0.id == choice.modelIdentifier && $0.packageFormat == choice.format && $0.isLoadable
                    }
                },
                selectModelChoice: { choice, thread, turn in
                    guard choice.use == .single,
                          let model = library.models.first(where: {
                              $0.id == choice.modelIdentifier && $0.packageFormat == choice.format && $0.isLoadable
                          }) else { throw ScheduledTaskError.unavailableModel }
                    if let current = try routing.choice(for: thread),
                       current.modelIdentifier == choice.modelIdentifier,
                       current.format == choice.format, current.use == choice.use,
                       let stamp = try? routing.route(for: thread, library: library) {
                        if !turn.matchesModelRoute(stamp) {
                            try store.saveQueuedModelChoice(current, for: turn, in: thread)
                        }
                        return
                    }
                    try routing.select(model, use: choice.use, for: thread, preparingQueuedTurn: turn)
                },
                routeStamp: { try routing.route(for: $0, library: library) }
            )
            // Compare starts as the composer starts it; Documents and the
            // return from it need the knowledge owner.
            environment.startComparison = { thread, turn, prepared in
                try routing.startScheduledComparison(turn, in: thread, library: library, prepared: prepared)
            }
            environment.lanes = {
                [routing.owners.primary, routing.owners.secondary].map { .init(runtime: $0.runtime, controller: $0.controller) }
            }
            environment.namesModelAtCreation = true
            if let knowledge {
                environment.prepareDocuments = { thread, turn, choice, folder, isCurrent in
                    try await knowledge.prepareScheduledDocuments(thread: thread, turn: turn, choice: choice,
                                                                  folder: folder, isCurrent: isCurrent)
                }
                environment.needsOrdinaryPreparation = { routing.owners.isRetrievalTextMode }
                environment.prepareOrdinaryRun = { try await knowledge.prepareForOrdinaryConversation() }
            }
        } else {
            environment = .init(
                lane: { thread in
                    thread.modelChoiceData == nil ? .init(runtime: runtime, controller: controller) : nil
                },
                model: { _ in library.selectedModel },
                beginPreparation: { library.beginComposerPreparation(for: $0) },
                endPreparation: { library.endComposerPreparation(for: $0) }
            )
            environment.lanes = { [.init(runtime: runtime, controller: controller)] }
        }
        let coordinator = ScheduledTaskCoordinator(store: store, environment: environment)
        let tools: @MainActor (ChatThread, ScheduledTaskToolService.Owner) throws -> ScheduledTaskToolService = { [weak coordinator] thread, owner in
            guard let coordinator else { throw ScheduledTaskError.unavailable }
            return try coordinator.toolService(for: thread, isCurrent: owner.isCurrent)
        }
        if let owners {
            owners.primary.controller.scheduledTaskTools = tools
            owners.secondary.controller.scheduledTaskTools = tools
        } else {
            controller.scheduledTaskTools = tools
        }
        return coordinator
    }
}

@main
enum LLMiniEntryPoint {
    @MainActor
    static func main() {
        #if DEBUG || LLMINI_RELEASE_ACCEPTANCE
        do {
            if let profile = try AppLaunchPolicy.testIsolationProfile(
                environment: ProcessInfo.processInfo.environment,
                readProfile: { try String(contentsOfFile: $0, encoding: .utf8) }) {
                var error: UnsafeMutablePointer<CChar>?
                precondition(profile.withCString { initializeTestPreferenceIsolation($0, 0, &error) } == 0,
                             "Cannot install explicit test sandbox")
                print("Isolated test sandbox enabled")
            }
        } catch {
            preconditionFailure("Cannot read explicit test sandbox profile")
        }
        #endif
        if let status = ChatStoreErasure.handleCommandLine(CommandLine.arguments,
                                                           expectedStoreURL: ChatStoreErasure.expectedStoreURL) {
            exit(status)
        }
        LLMiniApp.main()
    }
}

struct LLMiniApp: App {
    @NSApplicationDelegateAdaptor(ApplicationDelegate.self)
    private var applicationDelegate

    @State private var productionServices: ProductionAppServices?
    @State private var startupFailure: AppStartupFailure?

    init() {
        let startup = AppLaunchPolicy.makeProductionServicesIfAllowed(
            environment: ProcessInfo.processInfo.environment,
            factory: { Result { try ProductionAppServices() } }
        )
        if startup != nil { AppThemePolicy.apply(AppThemePolicy.chosen()) }
        switch startup {
        case .success(let services):
            _productionServices = State(initialValue: services)
            _startupFailure = State(initialValue: nil)
        case .failure(let error):
            _productionServices = State(initialValue: nil)
            _startupFailure = State(initialValue: error as? AppStartupFailure
                ?? AppStartupFailure(primaryReason: error.localizedDescription))
        case nil:
            _productionServices = State(initialValue: nil)
            _startupFailure = State(initialValue: nil)
        }
        #if DEBUG
        NativeProcessLifecycleProof.startIfRequested(delegate: applicationDelegate, productionServicesStarted: startup != nil)
        #endif
    }

    var body: some Scene {
        WindowGroup {
            if let services = productionServices {
                ContentView(
                    chatController: services.chatController,
                    applicationDelegate: applicationDelegate,
                    macOSPermissions: .shared
                )
                .environment(\.appIntroduction, services.introduction)
                .environment(\.appUpdates, services.updates)
                .environment(\.appUpdateStartupGate, services.updateStartupGate)
                .environment(services.library)
                .environment(services.runtime)
                .environment(services.skillLibrary)
                .environment(services.personaLibrary)
                .environment(services.chatStore)
                .environment(\.chatModelRouting, services.modelRouting)
                .environment(\.knowledgeApplication, services.knowledgeApplication)
                .environment(\.scheduledTasks, services.scheduledTasks)
                .environment(\.knowledgeUnavailableReason, services.knowledgeUnavailableReason)
                .environment(\.modelComparisonUnavailableReason, services.modelComparisonUnavailableReason)
                .frame(
                    minWidth: AppWindowLayoutPolicy.minimumWidth,
                    minHeight: AppWindowLayoutPolicy.minimumHeight
                )
            } else if let failure = startupFailure {
                AppStartupFailureView(failure: failure)
            } else {
                // Do not mount ContentView: its appearance and task modifiers
                // install shutdown handling, scan models, and monitor queues,
                // system memory and idle unload. Tests own their own fixtures.
                Text("LLMmini isolated test host")
                    .accessibilityIdentifier("app.isolatedTestHost")
            }
        }
#if DEBUG
        .defaultLaunchBehavior(HostMemory.benchMeasurements == nil ? .automatic : .suppressed)
#endif
        .windowStyle(.hiddenTitleBar)
        .defaultSize(
            width: AppWindowLayoutPolicy.defaultWidth,
            height: AppWindowLayoutPolicy.defaultHeight
        )
        .commands {
            CommandGroup(replacing: .newItem) {}
            CommandGroup(replacing: .appInfo) {
                Button("About LLMmini") {
                    showAboutPanel()
                }
            }
            // AppKit's own Quit command ends in `terminate`, which AppKit
            // ignores while a sheet is attached: Command-Q then did nothing.
            CommandGroup(replacing: .appTermination) {
                Button("Quit LLMmini") {
                    _ = applicationDelegate.requestQuit(.menu)
                }
                .keyboardShortcut("q", modifiers: .command)
            }
        }
    }

    private func showAboutPanel() {
        let credits = NSMutableAttributedString(
            string: "Support LLMmini development on Ko-fi"
        )
        credits.addAttribute(
            .link,
            value: LLMiniExternalLinks.koFi,
            range: NSRange(location: 0, length: credits.length)
        )
        NSApplication.shared.orderFrontStandardAboutPanel(options: [
            .credits: credits,
        ])
        NSApplication.shared.activate()
    }
}

#if DEBUG || LLMINI_RELEASE_ACCEPTANCE
@_silgen_name("sandbox_init")
private func initializeTestPreferenceIsolation(_ profile: UnsafePointer<CChar>, _ flags: UInt64,
    _ error: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>) -> Int32
#endif


#if DEBUG
/// Explicit isolated Debug-host acceptance entry point. It mounts no owner
/// services, loads no weights, and exercises actual AppKit Quit/crash recovery.
/// It runs only in the Debug host and only when the launcher opts in.
@MainActor
private enum NativeProcessLifecycleProof {
    static func startIfRequested(delegate: ApplicationDelegate, productionServicesStarted: Bool) {
        let environment = ProcessInfo.processInfo.environment
        guard !productionServicesStarted, let scenario = environment["LLMINI_PROCESS_LIFECYCLE_PROOF"],
              AppLaunchPolicy.isIsolatedTestHost(environment: environment),
              ProcessLifecycleProofGate.permits(bundleIdentifier: Bundle.main.bundleIdentifier, environment: environment),
              let directory = environment["LLMINI_PROCESS_LIFECYCLE_DIRECTORY"] else { return }
        let root = URL(fileURLWithPath: directory), project = root.appendingPathComponent("project")
        let app = NSApplication.shared
        app.setActivationPolicy(scenario == "update-relaunched" ? .accessory : .prohibited)
        Task { @MainActor in
            do {
                try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
                if scenario == "update-relaunched" {
                    try await acknowledgeUpdate(in: root, delegate: delegate)
                    return
                }
                if scenario == "update", let own = AppUpdateProcessIdentity.read(getpid()) {
                    try JSONEncoder().encode(own).write(to: root.appendingPathComponent("owner-update.json"), options: .atomic)
                }
                let registry = TerminalBackgroundProcesses.shared
                guard registry.recover(at: root.appendingPathComponent("terminal-processes.json")) else {
                    throw GitChildControl.CleanupFailure()
                }
                // The proof waits for the reaper so a crash scenario is deterministic.
                _ = await registry.installCrashReaper().value
                if scenario == "update" {
                    try await stageUpdate(in: root, project: project, delegate: delegate)
                    return
                }
                let supervisor = RunSupervisor()
                var handle: RunSupervisor.RunHandle?
                var command: Task<TerminalRunner.ExecutionResult, Error>?
                if scenario != "recover" {
                    guard let runner = TerminalRunner.bundledIfAvailable() else { throw TerminalError.unavailable }
                    let text = ["crash", "stop", "failure"].contains(scenario)
                        ? "/usr/bin/python3 detach.py >/dev/null 2>&1"
                        : "nohup /bin/sleep 900 >/dev/null 2>&1 & echo $! > child.pid" + (scenario == "quit-running" ? "; wait" : "")
                    if scenario == "stop" || scenario == "failure" {
                        handle = try supervisor.start(operation: { runID in
                            _ = try await runner.run(rootURL: project, workingDirectory: nil,
                                command: text, useUserShell: false,
                                backgroundOwner: .init(runID: runID.uuid, taskID: nil, chatID: UUID(), chatScope: nil))
                            while !FileManager.default.fileExists(atPath: root.appendingPathComponent("go-" + scenario).path) {
                                try await Task.sleep(for: .milliseconds(20))
                            }
                            if scenario == "failure" { throw TerminalError.unavailable }
                            try await Task.sleep(for: .seconds(600))
                        }, cleanup: { runID, _ in
                            _ = await registry.stop(runID: runID.uuid).value
                        })
                    } else if environment["LLMINI_PROCESS_LIFECYCLE_ROUTE"] == "pty" {
                        let group = WorkspaceShellSessions.shared.group(for: project)
                        group.addShell()
                        guard let tab = group.tabs.last else { throw TerminalError.unavailable }
                        tab.sendLifecycleProofCommand(text)
                    } else {
                        let task = Task { try await runner.run(rootURL: project, workingDirectory: nil,
                            command: text, useUserShell: false) }
                        command = task
                        if scenario != "quit-running" { _ = try await task.value }
                    }
                    let deadline = ContinuousClock.now + .seconds(5)
                    while !FileManager.default.fileExists(atPath: project.appendingPathComponent("child.pid").path), ContinuousClock.now < deadline {
                        try await Task.sleep(for: .milliseconds(20))
                    }
                    guard FileManager.default.fileExists(atPath: project.appendingPathComponent("child.pid").path) else {
                        throw TerminalError.unavailable
                    }
                }
                if environment["LLMINI_PROCESS_LIFECYCLE_OTHER_TAB"] == "1" {
                    WorkspaceShellSessions.shared.group(for: project).addShell()
                }
                delegate.install {
                    try? await supervisor.shutdown()
                    command?.cancel(); _ = try? await command?.value
                    await WorkspaceShellSessions.shared.shutdown()
                    await UserShellEnvironment.shared.shutdown()
                    return true
                }
                let receipt: [String: Any] = ["scenario": scenario, "pid": getpid(),
                    "bundleID": Bundle.main.bundleIdentifier ?? "", "home": NSHomeDirectory(),
                    "project": project.path, "journal": root.appendingPathComponent("terminal-processes.json").path]
                try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
                    .write(to: root.appendingPathComponent("ready-" + scenario + ".json"))
                while !FileManager.default.fileExists(atPath: root.appendingPathComponent("go-" + scenario).path) {
                    try await Task.sleep(for: .milliseconds(20))
                }
                if let handle {
                    if scenario == "stop" { _ = supervisor.requestCancellation(for: handle.id) }
                    let outcome = try await supervisor.wait(for: handle)
                    try JSONSerialization.data(withJSONObject: ["outcome": String(describing: outcome)], options: [.sortedKeys])
                        .write(to: root.appendingPathComponent("stopped.json"))
                    while !FileManager.default.fileExists(atPath: root.appendingPathComponent("go-quit").path) {
                        try await Task.sleep(for: .milliseconds(20))
                    }
                }
                RunLoop.main.perform { MainActor.assumeIsolated { app.terminate(nil) } }
            } catch {
                _ = await TerminalBackgroundProcesses.shared.shutdown().value
                try? String(describing: error).write(to: root.appendingPathComponent("failure.txt"), atomically: true, encoding: .utf8)
                exit(2)
            }
        }
    }

    /// Uses the production staged handoff and actual AppKit Quit. Only an
    /// explicitly isolated, opted-in Debug host can reach this signed-fixture route.
    private static func stageUpdate(in root: URL, project: URL, delegate: ApplicationDelegate) async throws {
        let parent = try AppUpdateDirectory(root)
        let current = try AppUpdateDirectory(parent: parent, name: "Installed.app")
        let incoming = try AppUpdateDirectory(parent: parent, name: "Incoming.app")
        let requirement = try AppUpdateCodeIdentity.requirement(at: current.url)
        try AppUpdateCodeIdentity.validate(current, requirement: requirement)
        let replacementRequirement = try AppUpdateCodeIdentity.approveReplacement(incoming, requirement: requirement)
        let old = try AppUpdateCodeIdentity.metadata(current), new = try AppUpdateCodeIdentity.metadata(incoming)
        try AppUpdateCodeIdentity.verifyNewer(incoming, current: current, expected: new.build, running: old)
        let owned = try AppOwnedInstallationDirectory(parent: parent, name: ".LLMmini-update-" + UUID().uuidString, kind: "app-update")
        let stage = owned.directory
        guard renameatx_np(parent.fd, "Incoming.app", stage.fd, AppUpdateRecord.candidate, UInt32(RENAME_EXCL)) == 0 else {
            try? owned.discard(); throw AppUpdateDirectory.error()
        }
        let own = AppUpdateProcessIdentity.read(getpid())
        guard let own, let runner = TerminalRunner.bundledIfAvailable() else { throw AppUpdateFailure.launch }
        _ = try await runner.run(rootURL: project, workingDirectory: nil,
            command: "nohup /bin/sleep 900 >/dev/null 2>&1 & echo $! > child.pid", useUserShell: false)
        let record = AppUpdateRecord(nonce: UUID(), parent: own, parentDirectory: parent.identity,
            stageDirectory: stage.identity, appName: "Installed.app", oldApp: current.identity, newApp: incoming.identity,
            requirement: requirement, runningBuild: old.build, bundleIdentifier: old.identifier, newBuild: new.build,
            replacementRequirement: requirement.adHoc == nil ? nil : replacementRequirement)
        try stage.write(try record.encoded(), name: AppUpdateRecord.filename)
        delegate.install { true }
        _ = try AppUpdateInstaller.stageHandoff(delegate: delegate, current: current, stage: stage, owned: owned,
            helperURL: Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/LLMiniUpdateHelper"),
            lease: AppUpdateWorkLease {}, failed: {
                try? Data("handoff failed".utf8).write(to: root.appendingPathComponent("failure.txt"))
            })
        let receipt: [String: Any] = ["pid": getpid(), "bundleID": Bundle.main.bundleIdentifier ?? "",
            "home": NSHomeDirectory(), "project": project.path, "stage": stage.url.path]
        try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
            .write(to: root.appendingPathComponent("ready-update.json"))
        while !FileManager.default.fileExists(atPath: root.appendingPathComponent("go-update").path) {
            try await Task.sleep(for: .milliseconds(20))
        }
        RunLoop.main.perform { MainActor.assumeIsolated { NSApplication.shared.terminate(nil) } }
    }

    private static func acknowledgeUpdate(in root: URL, delegate: ApplicationDelegate) async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_PROCESS_UPDATE_FULL_PROOF"] == "1",
              environment["LLMINI_TEST_PREF_ISOLATION"] == "1",
              NSHomeDirectory() == root.appendingPathComponent("home").path,
              Bundle.main.bundleURL.standardizedFileURL == root.appendingPathComponent("Installed.app"),
              let build = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String,
              let own = AppUpdateProcessIdentity.read(getpid()) else { throw AppUpdateFailure.invalidRecord }
        // The actual SwiftUI isolated-host scene must have mounted its native
        // window before exercising the production acknowledgement validator.
        let app = NSApplication.shared, deadline = ContinuousClock.now + .seconds(10)
        while !app.windows.contains(where: { $0.canBecomeMain && $0.contentView != nil }), ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(25))
        }
        guard let window = app.windows.first(where: { $0.canBecomeMain && $0.contentView != nil }) else { throw AppUpdateFailure.launch }
        window.makeKeyAndOrderFront(nil)
        guard window.isVisible else { throw AppUpdateFailure.launch }
        delegate.install { true }
        let receipt: [String: Any] = ["pid": own.pid, "seconds": own.seconds, "microseconds": own.microseconds,
            "build": build, "bundleID": Bundle.main.bundleIdentifier ?? "", "bundle": Bundle.main.bundleURL.path,
            "home": NSHomeDirectory(), "arguments": CommandLine.arguments, "windowVisible": window.isVisible,
            "ownerServicesStarted": false, "sandboxProfile": environment["LLMINI_TEST_FS_SANDBOX_PROFILE"] ?? ""]
        try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
            .write(to: root.appendingPathComponent("launch-" + build + ".json"), options: .atomic)
        if Bundle.main.object(forInfoDictionaryKey: "LLMiniUpdateProofFailure") as? Bool == true {
            try await Task.sleep(for: .seconds(1))
            RunLoop.main.perform { MainActor.assumeIsolated { app.terminate(nil) } }
            return
        }
        if CommandLine.arguments.contains("--update-ack") {
            let accepted = await AppUpdateLaunchAcknowledgement.writeIfRequested()
            try JSONSerialization.data(withJSONObject: ["pid": own.pid, "accepted": accepted], options: [.sortedKeys])
                .write(to: root.appendingPathComponent("acknowledged-" + build + ".json"), options: .atomic)
            guard accepted else { throw AppUpdateFailure.acknowledgement }
        }
    }
}
#endif
