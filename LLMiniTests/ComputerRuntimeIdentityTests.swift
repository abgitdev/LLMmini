import SwiftData
import XCTest
@testable import LLMini

@MainActor
final class ComputerRuntimeIdentityTests: XCTestCase {
    private final class Permissions: ComputerPermissionProviding {
        func currentState() -> ComputerPermissionState {
            .init(screenCapture: true, accessibility: true)
        }
        func requestScreenCapture() -> Bool { true }
        func requestAccessibility() -> Bool { true }
    }

    private final class FailingAccess: ChatRuntimeAccess {
        private(set) var resetIdentities: [ChatRuntimeIdentity] = []

        func runtimeDescriptor(for identity: ChatRuntimeIdentity) throws -> ChatRuntimeDescriptor {
            throw ChatPersistenceError.missingModel
        }

        func resetContextUsage(for identity: ChatRuntimeIdentity) throws {
            resetIdentities.append(identity)
            throw ChatPersistenceError.injectedSaveFailure(operation: "reset computer context usage")
        }
    }

    func testEqualChatUUIDsInSeparateContextsDoNotShareAppGrantsOrDeletion() throws {
        let firstContainer = try TemporaryChatStore.makeContainer()
        let secondContainer = try TemporaryChatStore.makeContainer()
        let firstContext = ModelContext(firstContainer)
        let secondContext = ModelContext(secondContainer)
        let first = ChatThread()
        let second = ChatThread()
        second.id = first.id
        firstContext.insert(first)
        secondContext.insert(second)
        let firstDescriptor = first.runtimeDescriptor
        let secondDescriptor = second.runtimeDescriptor
        XCTAssertEqual(firstDescriptor.id, secondDescriptor.id)
        XCTAssertNotEqual(firstDescriptor.identity, secondDescriptor.identity)

        let app = ComputerAppChoice(bundleIdentifier: "com.apple.TextEdit", applicationName: "TextEdit")
        let coordinator = ComputerAppCoordinator(permissions: Permissions(), appCatalog: { [app] })
        try coordinator.allow(app, for: firstDescriptor)
        XCTAssertNil(coordinator.access(for: secondDescriptor))
        try coordinator.allow(app, for: secondDescriptor)
        let secondGrant = try XCTUnwrap(coordinator.access(for: secondDescriptor))

        coordinator.removeAccess(forDeletedChatID: firstDescriptor.identity)
        XCTAssertNil(coordinator.access(for: firstDescriptor))
        XCTAssertEqual(coordinator.access(for: secondDescriptor), secondGrant)
        try coordinator.revoke(for: firstDescriptor)
        XCTAssertEqual(coordinator.access(for: secondDescriptor), secondGrant)
    }

    func testComputerInvalidationReportsOwnerSaveFailureWithExactIdentity() {
        let access = FailingAccess()
        let runtime = RuntimeCoordinator()
        runtime.chatAccess = access
        let descriptor = ChatThread().runtimeDescriptor

        runtime.invalidateComputerUse(for: descriptor)

        XCTAssertEqual(access.resetIdentities, [descriptor.identity])
        XCTAssertEqual(runtime.computerPersistenceWarning,
                       "Injected save failure: reset computer context usage")
        XCTAssertNil(runtime.computerUse.target(for: descriptor))
        XCTAssertFalse(runtime.computerUse.retainsLoadedModel("unloaded-fixture"))
    }
}
