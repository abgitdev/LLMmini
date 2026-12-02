import Foundation
import SwiftData
import XCTest
@testable import LLMini

/// A scheduled task names its model from the moment it exists, and a new chat
/// starts with the model picked last. Metadata only: no model is loaded, no
/// models folder is read, and every preference lives in memory.

private struct PinCatalog: ModelCatalogScanning {
    let models: [DiscoveredModel]
    func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: models) }
}

private func pinModel(_ name: String, incompatibilities: [ModelIncompatibilityReason] = []) -> DiscoveredModel {
    DiscoveredModel(name: name, inspection: .init(
        canonicalURL: URL(fileURLWithPath: "/fixture/pin/\(name)"), format: .mlxSafetensors,
        architecture: "fixture", kind: .llm, capabilities: .init(),
        weightLayout: .single("model.safetensors"), sizeBytes: 1,
        incompatibilities: incompatibilities, preOpensThinking: false,
        directEntryCount: 1, isModelPackage: true))
}

@MainActor
private final class PinClock {
    var now: Date
    init(_ now: Date) { self.now = now }
}

/// The app's own routing and library behind the scheduler, wired as the app
/// wires them, with `namesModelAtCreation` on.
@MainActor
private final class PinHarness {
    let store: ChatStore
    let thread: ChatThread
    let owners: DualModelRuntimeOwners
    let library: ModelLibrary
    let routing: ChatModelRouting
    let coordinator: ScheduledTaskCoordinator
    let calendar: Calendar
    let clock: PinClock
    let x: DiscoveredModel, y: DiscoveredModel, z: DiscoveredModel

    init() async throws {
        let x = pinModel("X-chosen"), y = pinModel("Y-later"), z = pinModel("Z-chat-own")
        self.x = x; self.y = y; self.z = z
        let root = TestFixtureDirectory.root.appendingPathComponent("ModelPinning-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
        self.store = store
        thread = try store.createThread(mode: .local)
        let owners = try DualModelRuntimeOwners(store: store,
            appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas")),
            sharedMemoryStore: PersistentMemoryStore())
        self.owners = owners
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false,
            scanner: PinCatalog(models: [pinModel("A-first"), x, y, z]), externalEngineLayout: nil)
        self.library = library
        await library.scan()
        let routing = ChatModelRouting(owners: owners, store: store)
        self.routing = routing
        routing.installControllerAdmission(library: library)
        routing.restoreRoutes()
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = TimeZone(identifier: "Asia/Manila")!
        calendar.locale = Locale(identifier: "en_US_POSIX")
        self.calendar = calendar
        let clock = PinClock(calendar.date(from: DateComponents(year: 2026, month: 9, day: 13, hour: 14, minute: 55))!)
        self.clock = clock
        var environment = ScheduledTaskCoordinator.Environment(
            lane: { chat in
                guard let stamp = try? routing.route(for: chat, library: library),
                      let lane = try? routing.lane(for: stamp) else { return nil }
                return .init(runtime: lane.runtime, controller: lane.controller)
            },
            model: { try? routing.model(for: $0, library: library) },
            publishRoutes: { routing.restoreRoutes() },
            modelForChoice: { choice in
                library.models.first {
                    $0.id == choice.modelIdentifier && $0.packageFormat == choice.format && $0.isLoadable
                }
            },
            routeStamp: { try routing.route(for: $0, library: library) })
        environment.namesModelAtCreation = true
        coordinator = ScheduledTaskCoordinator(store: store, environment: environment, calendar: calendar,
            defaults: MemoryOnlyTestDefaults(), managesPower: false, clock: { clock.now })
    }

    func at(_ hour: Int, _ minute: Int, _ second: Int = 0) -> Date {
        calendar.date(from: DateComponents(year: 2026, month: 9, day: 13, hour: hour, minute: minute, second: second))!
    }

    /// The form's or the tool's draft with an empty Model field.
    func draft(_ title: String = "Calculator test") -> ScheduledTaskDraft {
        .init(title: title, instructions: "Write the calculator and run its tests.",
              firstRunAt: at(17, 0), recurrence: .once, destination: .thisChat, creationCallID: nil)
    }

    func facts(_ task: ScheduledTask) -> String {
        ScheduledTaskRowPolicy.facts(of: task, coordinator: coordinator,
            copy: .init(language: Locale(identifier: "en_US"), calendar: calendar))
    }

    func shutdown() async throws { try await owners.shutdown() }
}

final class ScheduledTaskModelPinTests: XCTestCase {
    @MainActor
    private func withHarness(_ body: @MainActor (PinHarness) async throws -> Void) async throws {
        let h = try await PinHarness()
        do { try await body(h); try await h.shutdown() }
        catch {
            do { try await h.shutdown() } catch { XCTFail("Owned runtimes did not join: \(error)") }
            throw error
        }
    }

    @MainActor
    func testAnEmptyModelFieldSavesTheLibrarysSelectionAndTheRunKeepsIt() async throws {
        try await withHarness { h in
            h.library.selectedModelID = h.x.id
            XCTAssertNil(h.thread.modelChoiceData)
            XCTAssertEqual(ScheduleTaskSheet.initialModelID(seed: nil, thread: h.thread, coordinator: h.coordinator), h.x.id,
                "The form shows the model before it is saved")
            let task = try await h.coordinator.create(h.draft(), origin: .user, in: h.thread)
            XCTAssertEqual(try ChatModelChoice.decode(task.modelChoiceData)?.modelIdentifier, h.x.id)
            XCTAssertEqual(try ChatModelChoice.decode(task.modelChoiceData)?.use, .single)
            XCTAssertEqual(task.modelDisplayName, h.x.name)
            XCTAssertNil(h.thread.modelChoiceData, "Saving the task leaves the chat's own choice alone")

            h.library.selectedModelID = h.y.id
            XCTAssertTrue(h.facts(task).contains(h.x.name), h.facts(task))
            XCTAssertFalse(h.facts(task).contains(h.y.name), h.facts(task))
            XCTAssertEqual(ScheduleTaskSheet.initialModelID(seed: ScheduledTaskFormSeed.editing(task), thread: h.thread, coordinator: h.coordinator),
                h.x.id, "Editing the task shows its own model")

            h.clock.now = h.at(17, 0, 1)
            await h.coordinator.materializeDueTasks(now: h.clock.now)
            let run = try XCTUnwrap(task.latestRun)
            XCTAssertEqual(try ChatModelChoice.decode(run.modelChoiceData)?.modelIdentifier, h.x.id,
                "The occurrence runs on the model the task was saved with")
            let turn = try XCTUnwrap(h.coordinator.pendingTurn(for: run))
            XCTAssertEqual(turn.modelIdentifier, h.x.id)
        }
    }

    @MainActor
    func testAnEmptyModelFieldInAChatWithItsOwnChoiceSavesThatChoice() async throws {
        try await withHarness { h in
            h.library.selectedModelID = h.x.id
            try h.routing.select(h.z, use: .single, for: h.thread)
            XCTAssertEqual(ScheduleTaskSheet.initialModelID(seed: nil, thread: h.thread, coordinator: h.coordinator), h.z.id)
            let task = try await h.coordinator.create(h.draft(), origin: .user, in: h.thread)
            XCTAssertEqual(try ChatModelChoice.decode(task.modelChoiceData)?.modelIdentifier, h.z.id)
            XCTAssertEqual(task.modelDisplayName, h.z.name)
            XCTAssertTrue(h.facts(task).contains(h.z.name), h.facts(task))
        }
    }

    @MainActor
    func testATaskTheModelSchedulesThroughTheToolNamesItsModelToo() async throws {
        try await withHarness { h in
            h.library.selectedModelID = h.x.id
            let service = try h.coordinator.toolService(for: h.thread)
            let draft = ScheduledTaskDraft(
                title: "", instructions: "Run the calculator tests again.",
                firstRunAt: h.at(18, 0), recurrence: .once, destination: .thisChat, creationCallID: UUID())
            try await service.preflight(draft)
            let receipt = try await service.schedule(draft)
            let task = try XCTUnwrap(h.coordinator.tasks.first { $0.id == receipt.id })
            XCTAssertEqual(task.origin, .agent)
            XCTAssertEqual(try ChatModelChoice.decode(task.modelChoiceData)?.modelIdentifier, h.x.id)
            XCTAssertEqual(task.modelDisplayName, h.x.name)
        }
    }

    /// SEC1 item 1: the approval binds the model preflight validated.
    @MainActor
    func testSec1AModelChangeWhileTheScheduleApprovalIsOpenRefusesTheSave() async throws {
        try await withHarness { h in
            h.library.selectedModelID = h.x.id
            let service = try h.coordinator.toolService(for: h.thread)
            let draft = ScheduledTaskDraft(
                title: "", instructions: "Run the calculator tests again.",
                firstRunAt: h.at(18, 0), recurrence: .once, destination: .thisChat, creationCallID: UUID())
            try await service.preflight(draft)
            h.library.selectedModelID = h.y.id
            do { _ = try await service.schedule(draft); XCTFail("A save after a model change succeeded") }
            catch { XCTAssertEqual("\(error)", "accessChangedDuringApproval") }
            XCTAssertTrue(h.coordinator.tasks.isEmpty)
        }
    }

    @MainActor
    func testATaskSavedWithoutAModelRunsAsBeforeAndItsCardNamesTheModelOfNow() async throws {
        try await withHarness { h in
            h.library.selectedModelID = h.x.id
            let task = try await h.coordinator.create(h.draft("Saved before"), origin: .user, in: h.thread)
            // As a task saved before this build: no model of its own.
            let session = try h.store.persistence.session(for: task.modelContext, operation: "legacy task fixture")
            try session.update(task) { $0.modelChoiceData = nil; $0.modelDisplayName = nil }
            try session.save(operation: "legacy task fixture")

            XCTAssertTrue(h.facts(task).contains(h.x.name), h.facts(task))
            h.library.selectedModelID = h.y.id
            XCTAssertTrue(h.facts(task).contains(h.y.name), "Resolved for display now: \(h.facts(task))")
            XCTAssertNil(task.modelChoiceData, "Drawing the card writes nothing")
            XCTAssertNil(task.modelDisplayName)

            h.clock.now = h.at(17, 0, 1)
            await h.coordinator.materializeDueTasks(now: h.clock.now)
            let run = try XCTUnwrap(task.latestRun)
            XCTAssertNil(run.modelChoiceData, "It follows its chat at run time, as it always did")
            let turn = try XCTUnwrap(h.coordinator.pendingTurn(for: run))
            XCTAssertNil(turn.modelIdentifier)
            XCTAssertNil(task.modelChoiceData)
        }
    }

    @MainActor
    func testWithNoModelToNameATaskIsRefused() async throws {
        try await withHarness { h in
            h.library.selectedModelID = nil
            XCTAssertEqual(ScheduleTaskSheet.initialModelID(seed: nil, thread: h.thread, coordinator: h.coordinator), "")
            do {
                _ = try await h.coordinator.create(h.draft(), origin: .user, in: h.thread)
                XCTFail("A task without a model to name was saved")
            } catch {
                XCTAssertEqual(error as? ScheduledTaskError, .unavailableModel)
            }
            XCTAssertTrue(h.coordinator.tasks.isEmpty)
        }
    }
}

final class ModelLibraryLastPickTests: XCTestCase {
    @MainActor
    func testThePickIsTheSelectionAfterTheNextStartUnlessItIsGone() async {
        let defaults = MemoryOnlyTestDefaults()
        let first = pinModel("A-first"), x = pinModel("X-picked")
        let before = ModelLibrary(rootPaths: [], defaults: defaults, scanner: PinCatalog(models: [first, x]),
                                  externalEngineLayout: nil)
        await before.scan()
        XCTAssertEqual(before.selectedModelID, first.id, "Nothing picked yet: the first loadable, as before")
        before.pick(x.id)
        XCTAssertEqual(before.selectedModelID, x.id)
        XCTAssertEqual(defaults.object(forKey: ModelLibrary.lastPickedModelKey) as? String, x.id,
                       "Only the model's identifier is kept")

        let restarted = ModelLibrary(rootPaths: [], defaults: defaults, scanner: PinCatalog(models: [first, x]),
                                     externalEngineLayout: nil)
        XCTAssertNil(restarted.selectedModelID)
        await restarted.scan()
        XCTAssertEqual(restarted.selectedModelID, x.id, "The pick, not the first by name")

        let gone = ModelLibrary(rootPaths: [], defaults: defaults, scanner: PinCatalog(models: [first]),
                                externalEngineLayout: nil)
        await gone.scan()
        XCTAssertEqual(gone.selectedModelID, first.id)

        let broken = ModelLibrary(rootPaths: [], defaults: defaults,
            scanner: PinCatalog(models: [first, pinModel("X-picked", incompatibilities: [.incompleteDownload])]),
            externalEngineLayout: nil)
        await broken.scan()
        XCTAssertEqual(broken.selectedModelID, first.id, "A pick that cannot load is not selected")

        let loaded = ModelLibrary(rootPaths: [], defaults: MemoryOnlyTestDefaults(),
            scanner: PinCatalog(models: [first, x]), externalEngineLayout: nil)
        await loaded.scan()
        loaded.selectedModelID = nil
        loaded.reconcileSelection(preferredModelID: x.id)
        XCTAssertEqual(loaded.selectedModelID, x.id, "Without a pick, the loaded model still comes first")
    }

    @MainActor
    func testALibraryThatKeepsNoSettingsRemembersNoPick() async {
        let defaults = MemoryOnlyTestDefaults()
        let first = pinModel("A-first"), x = pinModel("X-picked")
        let library = ModelLibrary(rootPaths: [], defaults: defaults, persistRootPaths: false,
                                   scanner: PinCatalog(models: [first, x]), externalEngineLayout: nil)
        await library.scan()
        library.pick(x.id)
        library.rememberPick(x.id, selectingNow: false)
        XCTAssertNil(defaults.object(forKey: ModelLibrary.lastPickedModelKey))
        defaults.set(x.id, forKey: ModelLibrary.lastPickedModelKey)
        let other = ModelLibrary(rootPaths: [], defaults: defaults, persistRootPaths: false,
                                 scanner: PinCatalog(models: [first, x]), externalEngineLayout: nil)
        await other.scan()
        XCTAssertEqual(other.selectedModelID, first.id)
    }

    /// The night of 23 Nov: chat 128 (its own model) was working on the primary
    /// lane while chats 129 and 130 and their tasks were made. A picker pick
    /// for another chat is refused then (the lane is busy); the model picked
    /// in a task's form is the pick, and it moves the selection at once
    /// because the working chat does not follow the selection.
    @MainActor
    func testAPickWhileAChatWithItsOwnChoiceWorksMovesTheSelectionAtOnce() async throws {
        try await withBusyPrimary(busyChatHasItsOwnChoice: true) { h in
            XCTAssertThrowsError(try h.routing.select(h.x, use: .single, for: h.picking)) {
                XCTAssertEqual($0 as? ChatModelRoutingError, .busy)
            }
            let working = try h.routing.route(for: h.working, library: h.library)
            XCTAssertTrue(h.routing.canChangeLibrarySelection)
            // What the task form (and the routed picker) does after its pick.
            h.library.rememberPick(h.x.id, selectingNow: h.routing.canChangeLibrarySelection)
            XCTAssertEqual(h.routing.presentationModel(for: h.fresh, library: h.library)?.id, h.x.id)
            XCTAssertEqual(try h.routing.model(for: h.fresh, library: h.library)?.id, h.x.id)
            XCTAssertEqual(try h.routing.route(for: h.working, library: h.library), working,
                           "The working chat's route does not read the selection")
            XCTAssertEqual(try h.routing.model(for: h.working, library: h.library)?.id, h.y.id)
        }
    }

    /// A lane working for a chat that follows the selection keeps it for the
    /// whole run: the pick is only remembered, and becomes the selection at
    /// the next start (or with a later pick made while the lane is idle).
    @MainActor
    func testAPickWhileAChatThatFollowsTheSelectionWorksWaitsForTheNextStart() async throws {
        try await withBusyPrimary(busyChatHasItsOwnChoice: false) { h in
            XCTAssertFalse(h.routing.canChangeLibrarySelection)
            h.library.rememberPick(h.x.id, selectingNow: h.routing.canChangeLibrarySelection)
            XCTAssertEqual(h.library.selectedModelID, h.first.id, "Unchanged during the run")
            XCTAssertEqual(try h.routing.model(for: h.working, library: h.library)?.id, h.first.id)
            XCTAssertEqual(h.defaults.object(forKey: ModelLibrary.lastPickedModelKey) as? String, h.x.id)
            let restarted = ModelLibrary(rootPaths: [], defaults: h.defaults,
                scanner: PinCatalog(models: [h.first, h.x, h.y]), externalEngineLayout: nil)
            await restarted.scan()
            XCTAssertEqual(restarted.selectedModelID, h.x.id, "At the next start")
        }
    }

    @MainActor
    private struct BusyPrimary {
        let store: ChatStore
        let defaults: MemoryOnlyTestDefaults
        let library: ModelLibrary
        let routing: ChatModelRouting
        let working: ChatThread, picking: ChatThread, fresh: ChatThread
        let first: DiscoveredModel, x: DiscoveredModel, y: DiscoveredModel
    }

    /// The primary lane generates (an active run) for `working`; nothing is loaded.
    @MainActor
    private func withBusyPrimary(busyChatHasItsOwnChoice: Bool,
                                 _ body: @MainActor (BusyPrimary) async throws -> Void) async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("BusyPick-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
        let working = try store.createThread(mode: .local)
        let picking = try store.createThread(mode: .local), fresh = try store.createThread(mode: .local)
        let owners = try DualModelRuntimeOwners(store: store,
            appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas")),
            sharedMemoryStore: PersistentMemoryStore())
        let primary = owners.primary
        do {
            let defaults = MemoryOnlyTestDefaults()
            let first = pinModel("A-first"), x = pinModel("X-picked"), y = pinModel("Y-working")
            let library = ModelLibrary(rootPaths: [], defaults: defaults,
                scanner: PinCatalog(models: [first, x, y]), externalEngineLayout: nil)
            await library.scan()
            let routing = ChatModelRouting(owners: owners, store: store)
            routing.restoreRoutes()
            if busyChatHasItsOwnChoice { try routing.select(y, use: .single, for: working) }
            XCTAssertTrue(routing.canChangeLibrarySelection, "Idle before the run")
            primary.controller.activeThreadReference = try store.persistence.reference(to: working, operation: "busy fixture")
            try primary.runtime.runSupervisor.start(operation: { _ in try await Task.sleep(for: .seconds(60)) })
            primary.controller.isGenerating = true
            XCTAssertTrue(primary.runtime.runSupervisor.hasActiveRun)
            try await body(.init(store: store, defaults: defaults, library: library, routing: routing,
                working: working, picking: picking, fresh: fresh, first: first, x: x, y: y))
            primary.controller.isGenerating = false
            _ = try await primary.runtime.runSupervisor.cancelAndWait()
            primary.controller.activeThreadReference = nil
            try await owners.shutdown()
        } catch {
            primary.controller.isGenerating = false
            _ = try? await primary.runtime.runSupervisor.cancelAndWait()
            primary.controller.activeThreadReference = nil
            do { try await owners.shutdown() } catch { XCTFail("Owned runtimes did not join: \(error)") }
            throw error
        }
    }

    /// The routed picker: the chat keeps its own choice, the pick is kept,
    /// and a chat without a choice shows and runs on the same model before
    /// and after a restart.
    @MainActor
    func testARoutedPickIsRememberedAndAChatWithoutAChoiceShowsWhatItRunsOn() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("LastPick-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
        let picked = try store.createThread(mode: .local)
        let fresh = try store.createThread(mode: .local)
        let owners = try DualModelRuntimeOwners(store: store,
            appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas")),
            sharedMemoryStore: PersistentMemoryStore())
        do {
            let defaults = MemoryOnlyTestDefaults()
            let first = pinModel("A-first"), x = pinModel("X-picked"), y = pinModel("Y-other")
            let library = ModelLibrary(rootPaths: [], defaults: defaults,
                scanner: PinCatalog(models: [first, x, y]), externalEngineLayout: nil)
            await library.scan()
            let routing = ChatModelRouting(owners: owners, store: store)
            routing.restoreRoutes()
            XCTAssertEqual(routing.presentationModel(for: fresh, library: library)?.id, first.id)

            // What RoutedModelPickerContent does on a pick.
            try routing.select(x, use: .single, for: picked)
            XCTAssertTrue(routing.canChangeLibrarySelection)
            library.rememberPick(x.id, selectingNow: routing.canChangeLibrarySelection)
            XCTAssertEqual(defaults.object(forKey: ModelLibrary.lastPickedModelKey) as? String, x.id)
            XCTAssertEqual(routing.presentationModel(for: fresh, library: library)?.id, x.id)
            XCTAssertEqual(try routing.model(for: fresh, library: library)?.id, x.id)
            XCTAssertEqual(try routing.model(for: picked, library: library)?.id, x.id)

            let restartedLibrary = ModelLibrary(rootPaths: [], defaults: defaults,
                scanner: PinCatalog(models: [first, x, y]), externalEngineLayout: nil)
            await restartedLibrary.scan()
            let restarted = ChatModelRouting(owners: owners, store: store)
            restarted.restoreRoutes()
            XCTAssertEqual(restarted.presentationModel(for: fresh, library: restartedLibrary)?.id, x.id,
                           "The composer of a chat without a choice")
            XCTAssertEqual(try restarted.model(for: fresh, library: restartedLibrary)?.id, x.id,
                           "What that chat runs on")
            XCTAssertEqual(try restarted.model(for: picked, library: restartedLibrary)?.id, x.id)

            // A later pick for another chat leaves a chat with its own choice alone.
            let other = try store.createThread(mode: .local)
            restarted.restoreRoutes()
            try restarted.select(y, use: .single, for: other)
            restartedLibrary.rememberPick(y.id, selectingNow: restarted.canChangeLibrarySelection)
            XCTAssertEqual(try restarted.model(for: picked, library: restartedLibrary)?.id, x.id)
            XCTAssertEqual(restarted.presentationModel(for: picked, library: restartedLibrary)?.id, x.id)
            XCTAssertEqual(try restarted.model(for: fresh, library: restartedLibrary)?.id, y.id)
            XCTAssertEqual(restarted.presentationModel(for: fresh, library: restartedLibrary)?.id, y.id)
            try await owners.shutdown()
        } catch {
            do { try await owners.shutdown() } catch { XCTFail("Owned runtimes did not join: \(error)") }
            throw error
        }
    }
}
