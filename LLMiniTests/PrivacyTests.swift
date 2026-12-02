import AppKit
import Foundation
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

final class PrivacyTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    func testNewBundleFamilyOwnsAllPersistentDefaultDirectories() throws {
        let namespace = LocalChatStore.directoryName
        XCTAssertEqual(LocalChatStore.storageNamespace(bundleIdentifier: nil), "io.github.abgitdev.llmmini.dev")
        XCTAssertTrue(namespace.hasPrefix("io.github.abgitdev.llmmini.dev"))
        XCTAssertEqual(Bundle.main.bundleIdentifier, namespace)
        let support = try XCTUnwrap(FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first)
            .appendingPathComponent(namespace, isDirectory: true)
        XCTAssertEqual(AgentPromptCacheStore.folderURL, support.appendingPathComponent("PromptCache", isDirectory: true))
        XCTAssertEqual(LocalLifecycleJournal.defaultDirectory, support.appendingPathComponent("LifecycleJournal", isDirectory: true))
        XCTAssertEqual(ModelProfileLibrary.localProfilesDirectory, support.appendingPathComponent("ModelProfiles", isDirectory: true))
        XCTAssertEqual(AppSkillLibrary.productionRootURL(), support.appendingPathComponent("Skills", isDirectory: true))
    }

    @MainActor
    func testFreshIdentityIgnoresAnotherInstallationsStoresAndPreferences() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("FreshIdentity-\(UUID())", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let manager = IdentityFixtureFileManager(home: root)
        let previous = "org.example.previous-installation"
        let support = root.appendingPathComponent("Library/Application Support", isDirectory: true)
        let previousStore = support.appendingPathComponent(previous).appendingPathComponent("Chats.store")
        let previousPreferences = root.appendingPathComponent("Library/Preferences/\(previous).plist")
        let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/Build276Chats.store")
        let storeBytes = try Data(contentsOf: fixture)
        let preferenceBytes = try PropertyListSerialization.data(fromPropertyList: [
            ModelLibrary.rootPathsKey: ["/Users/example/PreviousModels"],
            AppIntroduction.preferenceKey: "consumed"
        ], format: .binary, options: 0)
        for (url, bytes) in [(previousStore, storeBytes), (previousPreferences, preferenceBytes)] {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try bytes.write(to: url)
        }
        let defaults = MemoryOnlyTestDefaults()
        let current = support.appendingPathComponent(LocalChatStore.directoryName)
        let existing = AppIntroduction.hasExistingInstallation(preferences: defaults.dictionaryRepresentation(),
            currentDataExists: manager.fileExists(atPath: current.path))
        let introduction = AppIntroduction(defaults: defaults, existingInstallation: existing)
        XCTAssertFalse(existing)
        XCTAssertEqual(introduction.state, .pending)
        XCTAssertNil(defaults.stringArray(forKey: ModelLibrary.rootPathsKey))
        let store = try ChatStore(fileManager: manager, commandLogDirectory: root.appendingPathComponent("logs"),
            promptCacheStore: AgentPromptCacheStore(rootURL: root.appendingPathComponent("PromptCache")),
            backgroundProcesses: TerminalBackgroundProcesses())
        let currentStore = current.appendingPathComponent("Chats.store")
        XCTAssertEqual(try LocalChatStore.defaultStoreURL(fileManager: manager), currentStore)
        XCTAssertTrue(manager.fileExists(atPath: currentStore.path))
        XCTAssertNil(store.persistenceError)
        XCTAssertTrue(store.threads.isEmpty)
        XCTAssertTrue(introduction.claimAutomatic(eligible: true))
        XCTAssertEqual(try Data(contentsOf: previousStore), storeBytes)
        XCTAssertEqual(try Data(contentsOf: previousPreferences), preferenceBytes)
    }

    private final class IdentityFixtureFileManager: FileManager, @unchecked Sendable {
        let home: URL
        init(home: URL) { self.home = home; super.init() }
        override var homeDirectoryForCurrentUser: URL { home }
        override func url(for directory: FileManager.SearchPathDirectory, in domain: FileManager.SearchPathDomainMask,
                          appropriateFor url: URL?, create shouldCreate: Bool) throws -> URL {
            if directory == .applicationSupportDirectory { return home.appendingPathComponent("Library/Application Support", isDirectory: true) }
            return try super.url(for: directory, in: domain, appropriateFor: url, create: shouldCreate)
        }
    }

    func testDevelopmentBundleNamespaceNeverUsesOwnerStorePaths() {
        let owner = "io.github.abgitdev.llmmini"
        let development = owner + ".dev271"
        XCTAssertEqual(LocalChatStore.storageNamespace(bundleIdentifier: owner), owner)
        XCTAssertEqual(LocalChatStore.storageNamespace(bundleIdentifier: nil), owner + ".dev")
        XCTAssertEqual(LocalChatStore.storageNamespace(bundleIdentifier: development), development)
        XCTAssertEqual(PrivacyLifecycle.bundleIdentifier, LocalChatStore.directoryName)
        XCTAssertEqual(ChatStoreErasure.expectedStoreURL.deletingLastPathComponent().lastPathComponent,
                       LocalChatStore.directoryName)
    }

    func testMissingOrInvalidDevelopmentIdentityCannotFallBackToProductionStorage() {
        for identifier in [nil, "", ".", "..", "../io.github.abgitdev.llmmini", "bad/identity"] {
            XCTAssertEqual(LocalChatStore.storageNamespace(bundleIdentifier: identifier), "io.github.abgitdev.llmmini.dev")
        }
        XCTAssertEqual(LocalChatStore.storageNamespace(bundleIdentifier: "io.github.abgitdev.llmmini"),
                       "io.github.abgitdev.llmmini", "Shipping namespace resolution stays unchanged")
    }

    func testHostedStandardPreferencesUseDevelopmentDomainWithPersistenceBlocked() throws {
        let identifier = try XCTUnwrap(Bundle.main.bundleIdentifier)
        XCTAssertEqual(identifier, "io.github.abgitdev.llmmini.dev")
        XCTAssertTrue(AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment))
        guard ProcessInfo.processInfo.environment["LLMINI_TEST_PREF_ISOLATION"] == "1" else {
            throw XCTSkip("Explicit preference sandbox required for the standard-defaults write probe")
        }
        let key = "bundleIdentityProbe." + UUID().uuidString
        let value = UUID().uuidString
        UserDefaults.standard.set(value, forKey: key)
        defer { UserDefaults.standard.removeObject(forKey: key) }
        // Read only our development domain. Never inspect or mutate the owner's
        // production preferences, even to take a before/after snapshot.
        XCTAssertEqual(UserDefaults.standard.persistentDomain(forName: identifier)?[key] as? String, value)
        XCTAssertFalse(UserDefaults.standard.synchronize(), "The test sandbox must reject persistent preference writes")
    }

    @MainActor
    func testAutomaticTitlePresentationDoesNotRewriteStoredTitle() {
        let thread = ChatThread()
        XCTAssertEqual(thread.automaticTitleKindStorage, "chat")
        XCTAssertEqual(thread.displayTitle, String(localized: "New conversation"))
        XCTAssertEqual(thread.title, "New Chat")
        XCTAssertTrue(thread.isAutomaticTitlePlaceholder)

        thread.title = "An actual user request"
        XCTAssertEqual(thread.displayTitle, "An actual user request")
        XCTAssertFalse(thread.isAutomaticTitlePlaceholder,
                       "A changed title must not be hidden by stale automatic provenance")
    }

    @MainActor
    func testExplicitTitlesMatchingOldPlaceholdersRemainVerbatim() {
        for title in ["New Chat", "Новый чат", "New Council", "Settings", "A user title 🧰"] {
            let thread = ChatThread(title: title)
            XCTAssertEqual(thread.automaticTitleKindStorage, "custom")
            XCTAssertEqual(thread.displayTitle, title)
            XCTAssertFalse(thread.isAutomaticTitlePlaceholder, title)
        }
    }

    @MainActor
    func testLegacyTitleLocalizationRequiresAnUntouchedEmptyConversation() {
        for title in ["New Chat", "Новый чат", "New Council"] {
            let thread = ChatThread(title: title)
            thread.automaticTitleKindStorage = nil
            XCTAssertTrue(thread.isAutomaticTitlePlaceholder)
            XCTAssertEqual(thread.displayTitle, title == "New Council"
                           ? String(localized: "New Council") : String(localized: "New conversation"))
            let message = StoredMessage(role: "user", content: "Existing history")
            thread.messages.append(message)
            XCTAssertEqual(thread.displayTitle, title)
            XCTAssertFalse(thread.isAutomaticTitlePlaceholder,
                           "Legacy conversation content is evidence that its title must be preserved")
        }
    }

    @MainActor
    func testLocalChatHistorySurvivesContainerRecreation() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent(
            UUID().uuidString,
            isDirectory: true
        )
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let storeURL = directory.appendingPathComponent("Chats.store")
        let secret = "LOCAL_CHAT_\(UUID().uuidString)"
        do {
            let first = try LocalChatStore.makeContainer(at: storeURL)
            let context = ModelContext(first)
            let thread = ChatThread()
            let message = StoredMessage(role: "user", content: secret)
            message.thread = thread
            thread.messages.append(message)
            context.insert(thread)
            try context.save()
            XCTAssertEqual(try context.fetch(FetchDescriptor<ChatThread>()).count, 1)
        }

        let relaunched = try LocalChatStore.makeContainer(at: storeURL)
        let relaunchedContext = ModelContext(relaunched)
        let threads = try relaunchedContext.fetch(FetchDescriptor<ChatThread>())
        let messages = try relaunchedContext.fetch(FetchDescriptor<StoredMessage>())
        XCTAssertEqual(threads.count, 1)
        XCTAssertEqual(messages.map(\.content), [secret])
    }

    @MainActor
    func testQueuedTurnsCompactionAndInterruptedRunSurviveRelaunch() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent(
            UUID().uuidString,
            isDirectory: true
        )
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let storeURL = directory.appendingPathComponent("Chats.store")
        do {
            let container = try LocalChatStore.makeContainer(at: storeURL)
            let context = ModelContext(container)
            let thread = ChatThread(title: "Durable agent")
            thread.activeCompactionSummary = "Goal and verified next step"
            thread.compactedThroughTimestamp = .now
            thread.compactionCount = 2
            let queued = QueuedTurn(prompt: "Continue after restart", thread: thread)
            let run = AgentRunRecord(
                kind: "agent",
                goal: "Long task",
                status: .running,
                thread: thread
            )
            context.insert(thread)
            context.insert(queued)
            context.insert(run)
            try context.save()
        }

        let relaunched = try ChatStore(localStoreURL: storeURL)
        let thread = try XCTUnwrap(relaunched.threads.first)

        XCTAssertEqual(thread.sortedQueuedTurns.map(\.prompt), ["Continue after restart"])
        XCTAssertEqual(thread.activeCompactionSummary, "Goal and verified next step")
        XCTAssertEqual(thread.compactionCount, 2)
        XCTAssertEqual(thread.runRecords.first?.status, .interruptedByShutdown)
        XCTAssertNil(thread.runRecords.first?.nextRetryAt)
    }

    @MainActor
    func testTemporaryChatHistoryDoesNotSurviveContainerRecreation() throws {
        let first = try TemporaryChatStore.makeContainer()
        let firstContext = ModelContext(first)
        let thread = ChatThread()
        thread.isTemporaryStorage = true
        firstContext.insert(thread)
        try firstContext.save()
        XCTAssertEqual(try firstContext.fetch(FetchDescriptor<ChatThread>()).count, 1)

        let relaunched = try TemporaryChatStore.makeContainer()
        let relaunchedContext = ModelContext(relaunched)
        XCTAssertTrue(try relaunchedContext.fetch(FetchDescriptor<ChatThread>()).isEmpty)
    }

    @MainActor
    func testStandardChatCreationKeepsOrdinaryDefaults() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent(
            UUID().uuidString,
            isDirectory: true
        )
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let store = try ChatStore(
            localStoreURL: directory.appendingPathComponent("Chats.store")
        )
        let thread = try store.createThread(mode: .local)

        XCTAssertEqual(thread.title, "New Chat")
        XCTAssertTrue(thread.isAutomaticTitlePlaceholder)
        XCTAssertFalse(thread.isTemporary)
        XCTAssertFalse(thread.agentMode)
        XCTAssertFalse(thread.councilEnabled)
        XCTAssertNil(thread.councilConfiguration)
        XCTAssertNil(thread.councilExpertPresetIDStorage)
        XCTAssertNil(thread.councilCriticPresetIDStorage)
        XCTAssertNil(thread.councilChairPresetIDStorage)
    }

    @MainActor
    func testLocalCouncilCreationPersistsCompleteIntentBeforeRelaunch() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent(
            UUID().uuidString,
            isDirectory: true
        )
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let storeURL = directory.appendingPathComponent("Chats.store")

        do {
            let store = try ChatStore(localStoreURL: storeURL)
            let thread = try store.createThread(mode: .local, intent: .council)

            assertCouncilCreationDefaults(thread, isTemporary: false)
        }

        let relaunched = try ChatStore(localStoreURL: storeURL)
        let restored = try XCTUnwrap(relaunched.threads.first)
        XCTAssertEqual(relaunched.threads.count, 1)
        assertCouncilCreationDefaults(restored, isTemporary: false)
    }

    @MainActor
    func testLegacyAutoCoupledCouncilMigratesOnceButExplicitAgentCouncilPersists() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent(
            UUID().uuidString,
            isDirectory: true
        )
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let storeURL = directory.appendingPathComponent("Chats.store")

        do {
            let container = try LocalChatStore.makeContainer(at: storeURL)
            let context = ModelContext(container)
            let legacy = ChatThread(title: "Legacy Council")
            // Direct storage simulates a pre-decoupling database. Calling the
            // current computed setter would intentionally stamp the marker.
            legacy.councilEnabledStorage = true
            legacy.councilAgentChoiceExplicitStorage = nil
            legacy.agentMode = true
            context.insert(legacy)
            try context.save()
        }

        do {
            let migratedStore = try ChatStore(localStoreURL: storeURL)
            let migrated = try XCTUnwrap(migratedStore.threads.first)
            XCTAssertTrue(migrated.councilEnabled)
            XCTAssertFalse(migrated.agentMode)
            XCTAssertEqual(migrated.councilAgentChoiceExplicitStorage, true)

            migrated.agentMode = true
            try migrated.modelContext?.save()
        }

        let relaunched = try ChatStore(localStoreURL: storeURL)
        let explicit = try XCTUnwrap(relaunched.threads.first)
        XCTAssertTrue(explicit.councilEnabled)
        XCTAssertTrue(explicit.agentMode)
        XCTAssertEqual(explicit.councilAgentChoiceExplicitStorage, true)
    }

    @MainActor
    func testInterruptedGeneralCouncilSurvivesShutdownRecoveryAsGeneral() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent(
            UUID().uuidString,
            isDirectory: true
        )
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        // The reopened store can retain SQLite handles after this scope.
        // Keep this owned fixture until the external runner joins the host.
        let storeURL = directory.appendingPathComponent("Chats.store")

        do {
            let container = try LocalChatStore.makeContainer(at: storeURL)
            let context = ModelContext(container)
            let thread = ChatThread(title: "Interrupted general Council")
            thread.councilEnabled = true
            let record = AgentRunRecord(
                kind: "agent",
                goal: "Resume this question",
                status: .running,
                thread: thread
            )
            var state = AgentRuntime.AgentState(task: record.goal)
            state.councilConfiguration = CouncilConfiguration()
            state.permissionProfile = [.readOnly]
            state.completionRequirements = []
            state.councilRoleContextSnapshotStorage = "Frozen Council context"
            state.councilRoleContextPreparationStorage = .frozen
            record.runtimeState = state
            context.insert(thread)
            context.insert(record)
            try context.save()
        }

        let relaunched = try ChatStore(localStoreURL: storeURL)
        let record = try XCTUnwrap(relaunched.threads.first?.runRecords.first)
        XCTAssertEqual(record.status, .interruptedByShutdown)
        XCTAssertTrue(CouncilExecutionPolicy.isGeneralCouncilState(
            record.runtimeState
        ))
        XCTAssertTrue(ChatController().resumableRun(
            for: try XCTUnwrap(record.thread)
        ) === record)
    }

    @MainActor
    func testTemporaryCouncilCreationKeepsIntentButNeverEntersLocalHistory() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent(
            UUID().uuidString,
            isDirectory: true
        )
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let storeURL = directory.appendingPathComponent("Chats.store")

        do {
            let store = try ChatStore(localStoreURL: storeURL)
            let thread = try store.createThread(mode: .temporary, intent: .council)

            assertCouncilCreationDefaults(thread, isTemporary: true)
            XCTAssertEqual(store.threads.count, 1)
        }

        let relaunched = try ChatStore(localStoreURL: storeURL)
        XCTAssertTrue(relaunched.threads.isEmpty)
    }

    @MainActor
    func testChatStoreKeepsTemporaryChatsOutOfLocalHistory() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent(
            UUID().uuidString,
            isDirectory: true
        )
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let storeURL = directory.appendingPathComponent("Chats.store")

        do {
            let store = try ChatStore(localStoreURL: storeURL)
            let local = try store.createThread(mode: .local)
            local.title = "Saved locally"
            let temporary = try store.createThread(mode: .temporary)
            temporary.title = "Temporary only"
            try local.modelContext?.save()
            XCTAssertEqual(store.threads.count, 2)
            XCTAssertEqual(store.threads.filter(\.isTemporary).count, 1)
        }

        let relaunched = try ChatStore(localStoreURL: storeURL)
        XCTAssertEqual(relaunched.threads.map(\.title), ["Saved locally"])
        XCTAssertFalse(relaunched.threads[0].isTemporary)
        let attributes = try FileManager.default.attributesOfItem(atPath: storeURL.path)
        let permissions = attributes[.posixPermissions] as? NSNumber
        XCTAssertEqual(permissions?.intValue, 0o600)
    }

    @MainActor
    func testDeletingLocalThreadPersistsAndCascadesMessages() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent(
            UUID().uuidString,
            isDirectory: true
        )
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let storeURL = directory.appendingPathComponent("Chats.store")
        let container = try LocalChatStore.makeContainer(at: storeURL)
        let context = ModelContext(container)
        let thread = ChatThread()
        let message = StoredMessage(role: "assistant", content: "sensitive response")
        message.thread = thread
        thread.messages.append(message)
        context.insert(thread)
        try context.save()

        context.delete(thread)
        try context.save()

        XCTAssertTrue(try context.fetch(FetchDescriptor<ChatThread>()).isEmpty)
        XCTAssertTrue(try context.fetch(FetchDescriptor<StoredMessage>()).isEmpty)

        let relaunched = try LocalChatStore.makeContainer(at: storeURL)
        let relaunchedContext = ModelContext(relaunched)
        XCTAssertTrue(try relaunchedContext.fetch(FetchDescriptor<ChatThread>()).isEmpty)
        XCTAssertTrue(try relaunchedContext.fetch(FetchDescriptor<StoredMessage>()).isEmpty)
    }

    func testChatContentIsNotWrittenToUserDefaults() throws {
        let suiteName = "LLMini.PrivacyTests.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }
        let secret = "USER_DEFAULTS_SECRET_\(UUID().uuidString)"
        let thread = ChatDefaults.makeThread(defaults: defaults)
        thread.messages.append(StoredMessage(role: "user", content: secret))

        let serializedDefaults = String(describing: defaults.dictionaryRepresentation())
        XCTAssertFalse(serializedDefaults.contains(secret))
    }

    @MainActor
    func testStateRestorationIsDisabled() {
        let delegate = ApplicationDelegate()
        XCTAssertFalse(delegate.applicationShouldSaveApplicationState(.shared))
        XCTAssertFalse(delegate.applicationShouldRestoreApplicationState(.shared))
    }

    @MainActor
    private func assertCouncilCreationDefaults(
        _ thread: ChatThread,
        isTemporary: Bool,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(thread.title, "New Council", file: file, line: line)
        XCTAssertEqual(thread.automaticTitleKindStorage, "council", file: file, line: line)
        XCTAssertEqual(thread.displayTitle, String(localized: "New Council"), file: file, line: line)
        XCTAssertTrue(thread.isAutomaticTitlePlaceholder, file: file, line: line)
        XCTAssertEqual(thread.isTemporary, isTemporary, file: file, line: line)
        XCTAssertFalse(thread.agentMode, file: file, line: line)
        XCTAssertTrue(thread.councilEnabled, file: file, line: line)
        XCTAssertEqual(
            thread.councilAgentChoiceExplicitStorage,
            true,
            file: file,
            line: line
        )
        XCTAssertEqual(
            thread.councilExpertPresetIDStorage,
            PersonaPresetLibrary.defaultExpertID,
            file: file,
            line: line
        )
        XCTAssertEqual(
            thread.councilCriticPresetIDStorage,
            PersonaPresetLibrary.defaultCriticID,
            file: file,
            line: line
        )
        XCTAssertEqual(
            thread.councilChairPresetIDStorage,
            PersonaPresetLibrary.defaultChairID,
            file: file,
            line: line
        )
        XCTAssertEqual(
            thread.councilConfiguration?.expertPresetID,
            PersonaPresetLibrary.defaultExpertID,
            file: file,
            line: line
        )
        XCTAssertEqual(
            thread.councilConfiguration?.criticPresetID,
            PersonaPresetLibrary.defaultCriticID,
            file: file,
            line: line
        )
        XCTAssertEqual(
            thread.councilConfiguration?.chairPresetID,
            PersonaPresetLibrary.defaultChairID,
            file: file,
            line: line
        )
    }

    func testSourceAndEntitlementsPassPrivacyGuard() async throws {
        let repository = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let guardURL = repository.appendingPathComponent("scripts/privacy-guard.sh")
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/zsh")
        process.arguments = [guardURL.path]
        var environment = ProcessInfo.processInfo.environment
        environment["SRCROOT"] = repository.path
        environment["PATH"] = [
            "/Applications/ChatGPT.app/Contents/Resources",
            "/opt/homebrew/bin",
            "/usr/local/bin",
            "/usr/bin",
            "/bin",
        ].joined(separator: ":")
        process.environment = environment
        let result = try await runPrivacyGuardProcess(process)
        XCTAssertEqual(
            result.code,
            0,
            result.error
        )
    }

    private func runPrivacyGuardProcess(
        _ process: Process, timeout: TimeInterval = 30
    ) async throws -> (code: Int32, error: String) {
        let lease = registerOwnedProcess(process)
        let errors = Pipe()
        process.standardOutput = FileHandle.nullDevice
        process.standardError = errors
        let reader = Task.detached {
            let handle = errors.fileHandleForReading
            defer { try? handle.close() }
            var retained = Data()
            while let chunk = try? handle.read(upToCount: 16 * 1024), !chunk.isEmpty {
                // Continue draining after the diagnostic budget is full.
                retained.append(chunk.prefix(max(0, 64 * 1024 - retained.count)))
            }
            return retained
        }
        do {
            try process.run()
            try? errors.fileHandleForWriting.close()
            let deadline = ProcessInfo.processInfo.systemUptime + timeout
            while process.isRunning {
                guard ProcessInfo.processInfo.systemUptime < deadline else {
                    throw CocoaError(.executableRuntimeMismatch)
                }
                try await Task.sleep(for: .milliseconds(20))
            }
            let joined = await lease.cleanup()
            let diagnostics = await reader.value
            XCTAssertTrue(joined, "Privacy guard process and pipe descendants must join")
            return (process.terminationStatus, String(decoding: diagnostics, as: UTF8.self))
        } catch {
            try? errors.fileHandleForWriting.close()
            let joined = await lease.cleanup()
            _ = await reader.value
            XCTAssertTrue(joined, "Failed privacy guard must stop, reap and join its reader")
            throw error
        }
    }

    func testPrivacyGuardRunnerDrainsBeyondPipeCapacityAndBoundsDiagnostics() async throws {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/sh")
        process.arguments = ["-c", "/usr/bin/head -c 262144 /dev/zero >&2; exit 7"]
        let result = try await runPrivacyGuardProcess(process)
        XCTAssertEqual(result.code, 7)
        XCTAssertEqual(result.error.utf8.count, 64 * 1024)
        XCTAssertFalse(process.isRunning)
    }

    func testPrivacyGuardRunnerTimeoutStopsAndReapsTheOwnedProcess() async throws {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/sh")
        process.arguments = ["-c", "trap '' TERM; exec /bin/sleep 30"]
        do {
            _ = try await runPrivacyGuardProcess(process, timeout: 0.1)
            XCTFail("An unresponsive guard must reach its deadline")
        } catch {
            XCTAssertFalse(process.isRunning)
        }
    }

    func testPrivacyGuardFailsWhenOneSourceRootIsMissing() throws {
        try withPrivacyGuardFixture { root, run in
            try FileManager.default.removeItem(at: root.appendingPathComponent("Packages/LocalTokenizers/Sources"))
            let result = try run(nil)
            XCTAssertNotEqual(result.code, 0)
            XCTAssertTrue(result.error.contains("ripgrep scan failed"), result.error)
        }
    }

    func testPrivacyGuardReportsMissingRipgrepBeforeCheckingMarkers() throws {
        try withPrivacyGuardFixture { root, run in
            let emptyPath = root.appendingPathComponent("empty-bin")
            try FileManager.default.createDirectory(at: emptyPath, withIntermediateDirectories: true)
            let result = try run(emptyPath.path)
            XCTAssertNotEqual(result.code, 0)
            XCTAssertTrue(result.error.contains("ripgrep (rg) is required"), result.error)
        }
    }

    func testPrivacyGuardRejectsMalformedEntitlements() throws {
        try withPrivacyGuardFixture { root, run in
            try Data("not a plist".utf8).write(to: root.appendingPathComponent("LLMini/LLMini.entitlements"))
            let result = try run(nil)
            XCTAssertNotEqual(result.code, 0)
            XCTAssertTrue(result.error.contains("cannot parse"), result.error)
        }
    }

    func testPrivacyGuardAllowsOnlyTheExactUpdaterFileAndStillRejectsItsOtherNetworkingAPIs() throws {
        try withPrivacyGuardFixture { root, run in
            let file = root.appendingPathComponent("LLMini/Services/AppUpdateNetwork.swift")
            try Data("import Foundation\nlet request: URLRequest? = nil\nlet session: URLSession? = nil\n".utf8).write(to: file)
            XCTAssertEqual(try run(nil).code, 0)
            let copy = root.appendingPathComponent("LLMini/Models/AppUpdateNetwork.swift")
            try FileManager.default.copyItem(at: file, to: copy)
            XCTAssertNotEqual(try run(nil).code, 0)
            try FileManager.default.removeItem(at: copy)
            try Data("import Network\n".utf8).write(to: file)
            XCTAssertNotEqual(try run(nil).code, 0)
        }
    }

    private func withPrivacyGuardFixture(
        _ body: (URL, (String?) throws -> (code: Int32, error: String)) throws -> Void
    ) throws {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let root = TestFixtureDirectory.root.appendingPathComponent("PrivacyGuard-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        for path in ["LLMini/Models", "LLMini/Services", "LLMiniGitSandboxHelper", "LLMiniUpdateHelper", "Packages/LocalTokenizers/Sources",
                     "LLMini.xcodeproj/project.xcworkspace/xcshareddata/swiftpm"] {
            try FileManager.default.createDirectory(at: root.appendingPathComponent(path), withIntermediateDirectories: true)
        }
        try Data("isStoredInMemoryOnly: true\n\"LocalChats\"\ncloudKitDatabase: .none\n".utf8)
            .write(to: root.appendingPathComponent("LLMini/Models/Store.swift"))
        let plist = try PropertyListSerialization.data(fromPropertyList: [String: String](), format: .xml, options: 0)
        for path in ["LLMini/LLMini.entitlements", "LLMini/LLMini-AdHoc.entitlements", "LLMiniGitSandboxHelper/LLMiniGitSandboxHelper.entitlements", "LLMiniUpdateHelper/LLMiniUpdateHelper.entitlements"] {
            try plist.write(to: root.appendingPathComponent(path))
        }
        for path in ["project.yml", "LLMini.xcodeproj/project.pbxproj",
                     "LLMini.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved"] {
            try Data().write(to: root.appendingPathComponent(path))
        }
        try Data("import Foundation\n".utf8).write(to: root.appendingPathComponent("LLMini/Services/AppUpdateNetwork.swift"))
        try body(root) { pathOverride in
            let process = Process()
            TestProcessRegistry.shared.register(process)
            process.executableURL = URL(fileURLWithPath: "/bin/zsh")
            process.arguments = [repository.appendingPathComponent("scripts/privacy-guard.sh").path]
            var environment = ProcessInfo.processInfo.environment
            environment["SRCROOT"] = root.path
            environment["PATH"] = pathOverride ?? "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
            process.environment = environment
            let output = Pipe()
            process.standardOutput = output
            process.standardError = output
            try process.run()
            let data = output.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            return (process.terminationStatus, String(decoding: data, as: UTF8.self))
        }
    }

    @MainActor
    func testOpenFailurePreservesExistingDefaultAndExplicitStoreTriplets() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent(
            "StoreOpenFailure-\(UUID().uuidString)", isDirectory: true
        )
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        for explicit in [false, true] {
            let directory = root.appendingPathComponent(explicit ? "explicit" : "default")
            let destination = directory.appendingPathComponent("current/Chats.store")
            let existing = try writeStoreTriplet(at: destination, marker: "existing")
            var defaultResolutions = 0
            var openAttempts = 0
            let opening = LocalChatStore.OpeningDependencies(
                defaultStoreURL: { _ in
                    defaultResolutions += 1
                    return destination
                },
                makeContainer: { url in
                    openAttempts += 1
                    XCTAssertEqual(url, destination)
                    throw StoreOpenFailure.injected
                }
            )

            XCTAssertThrowsError(try ChatStore(
                localStoreURL: explicit ? destination : nil,
                opening: opening
            )) { error in
                XCTAssertEqual(error as? StoreOpenFailure, .injected)
            }
            XCTAssertEqual(openAttempts, 1)
            XCTAssertEqual(defaultResolutions, explicit ? 0 : 1)
            try assertStoreTriplet(at: destination, equals: existing)
        }
    }

    private enum StoreOpenFailure: Error, Equatable {
        case injected
    }

    private func writeStoreTriplet(at url: URL, marker: String) throws -> [String: Data] {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true
        )
        var bytes: [String: Data] = [:]
        for suffix in ["", "-wal", "-shm"] {
            let data = Data("\(marker)-\(suffix)-\(UUID().uuidString)".utf8)
            try data.write(to: URL(fileURLWithPath: url.path + suffix))
            bytes[suffix] = data
        }
        return bytes
    }

    private func assertStoreTriplet(at url: URL, equals bytes: [String: Data]) throws {
        for (suffix, expected) in bytes {
            XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: url.path + suffix)), expected)
        }
    }

    @MainActor
    func testUnavailableStoreDoesNotFatalAndHasEmptyHistory() throws {
        let store = try ChatStore(unavailableReason: "disk full")
        XCTAssertEqual(store.persistenceError, "disk full")
        XCTAssertTrue(store.threads.isEmpty)
    }

    @MainActor
    func testInterruptedRunWithOrphanedCheckpointIsUnknownNotSuccess() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent(
            UUID().uuidString,
            isDirectory: true
        )
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let storeURL = directory.appendingPathComponent("Chats.store")
        let runID: UUID
        do {
            let container = try LocalChatStore.makeContainer(at: storeURL)
            let context = ModelContext(container)
            let thread = ChatThread(title: "Crashed agent")
            let run = AgentRunRecord(
                kind: "agent",
                goal: "Edit a file",
                status: .running,
                thread: thread
            )
            run.runtimeState = AgentRuntime.AgentState(task: "Edit a file")
            runID = run.id
            let checkpoint = FileCheckpointRecord(
                runIdentifier: run.id,
                relativePath: "Move.swift",
                changeKind: .modified,
                resultingSHA256: "abc",
                thread: thread
            )
            context.insert(thread)
            context.insert(run)
            context.insert(checkpoint)
            thread.runRecords.append(run)
            thread.fileCheckpoints.append(checkpoint)
            try context.save()
        }

        let relaunched = try ChatStore(localStoreURL: storeURL)
        let record = try XCTUnwrap(
            relaunched.threads.first?.runRecords.first { $0.id == runID }
        )
        XCTAssertEqual(record.status, .interruptedByShutdown)
        XCTAssertEqual(
            record.lastError,
            "A workspace write may have landed before shutdown, but durable run proof is missing."
        )
        let summaries = record.runtimeState?.executionTrace.map(\.summary) ?? []
        XCTAssertTrue(
            summaries.contains(where: { $0.contains("OUTCOME_UNKNOWN") }),
            summaries.joined(separator: "\n")
        )
        XCTAssertFalse(
            record.runtimeState?.verifiedCompletionRequirements.contains(.workspaceMutation)
                ?? false
        )
    }

    @MainActor
    func testTheLifecycleJournalSwitchShowsNoSecondTitle() {
        let width = NSHostingView(rootView: LocalLifecycleJournalSettings.journalSwitch(.constant(true))).fittingSize.width
        // The switch alone is 38 pt wide; a visible title would add its own width.
        XCTAssertLessThan(width, 60)
    }
}
