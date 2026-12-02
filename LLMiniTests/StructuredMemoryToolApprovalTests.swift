// LOCAL DRAFT. Actual repository/dispatcher, no inference/native process/UI.
import Foundation
import MLXLMCommon
import SwiftData
import XCTest
@testable import LLMini

#if DEBUG
@MainActor
final class StructuredMemoryToolApprovalTests: XCTestCase {
    @MainActor
    private final class Fixture {
        let root: URL
        let store: ChatStore
        let chat: ChatThread
        var preparedRemember: [StructuredMemoryRememberApproval] = []
        var preparedForget: [StructuredMemoryForgetApproval] = []
        var rememberCommits = 0
        var forgetCommits = 0
        var committedNotifications = 0
        var legacyApprovals = 0
        var approvals: [(String, String)] = []
        var answer = true
        var onApproval: (@MainActor () throws -> Void)?
        var approvalError: Error?

        init(storage: MemoryFactStorage = .session) throws {
            root = TestFixtureDirectory.root.appendingPathComponent("MemoryToolApproval-\(UUID())")
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
            chat = try store.createThread(mode: .local)
            chat.modelContext?.autosaveEnabled = false
            try store.setMemoryFactStorage(storage, for: chat)
        }
        func access() throws -> MemoryFactAccess { try store.memoryFactAccess(for: chat, scope: .personal) }
        func facts() throws -> [MemoryFactSnapshot] { try store.structuredMemoryFacts.list(access()) }
        func prepareRemember(_ text: String, _ scope: StructuredMemoryToolScope, _ path: String?, _ callID: UUID) throws -> StructuredMemoryRememberApproval {
            guard scope == .personal, path == nil else { throw MemoryFactError.foreignAccess }
            let approval = StructuredMemoryRememberApproval(access: try access(), text: try MemoryFactPolicy.normalized(text), callID: callID)
            _ = try store.structuredMemoryFacts.list(approval.access)
            preparedRemember.append(approval)
            return approval
        }
        func prepareForget(_ id: UUID, _ scope: StructuredMemoryToolScope, _ path: String?, _ callID: UUID) throws -> StructuredMemoryForgetApproval? {
            guard scope == .personal, path == nil else { throw MemoryFactError.foreignAccess }
            let access = try access()
            guard let fact = try store.structuredMemoryFacts.list(access).first(where: { $0.id == id }) else { return nil }
            let approval = StructuredMemoryForgetApproval(access: access, fact: fact, callID: callID)
            preparedForget.append(approval)
            return approval
        }
        func commitRemember(_ approval: StructuredMemoryRememberApproval) throws -> MemoryFactMutation {
            rememberCommits += 1
            return try store.structuredMemoryFacts.remember(approval.text, access: approval.access,
                origin: .agentTool(threadID: approval.access.chat.threadID, callID: approval.callID))
        }
        func commitForget(_ approval: StructuredMemoryForgetApproval) throws {
            forgetCommits += 1
            try store.structuredMemoryFacts.delete(id: approval.fact.id,
                expectedRevision: approval.fact.revision, access: approval.access)
        }
        func service() -> StructuredMemoryToolService {
            StructuredMemoryToolService(
                prepareRemember: { [self] in try await prepareRemember($0, $1, $2, $3) },
                commitRemember: { [self] in try await commitRemember($0) },
                prepareForget: { [self] in try await prepareForget($0, $1, $2, $3) },
                commitForget: { [self] in try await commitForget($0) },
                requestApproval: { [self] title, detail in
                    approvals.append((title, detail))
                    do { try onApproval?() }
                    catch { approvalError = error; return false }
                    return answer
                },
                onCommittedMutation: { [self] in committedNotifications += 1 })
        }
        func toolbox(_ service: StructuredMemoryToolService? = nil) -> AgentToolbox {
            AgentToolbox(root: root, structuredMemoryService: service ?? self.service(),
                requestApproval: { [self] _, _ in legacyApprovals += 1; return true },
                onEvent: { _, _, _, _ in })
        }
        func run(_ call: AgentRuntime.ToolCall) async throws -> AgentRuntime.ToolResult {
            // The legacy service still has approval/storage invariants, but
            // remember/forget are no longer exposed by the Agent router.
            let toolbox = toolbox()
            let provider = AgentRuntime.ClosureToolProvider(definitions: [
                .init(name: "remember", description: "Legacy memory service", arguments: [
                    "fact": .init(kind: .string, isRequired: true), "scope": .init(kind: .string)
                ], permission: .workspaceMutation),
                .init(name: "forget", description: "Legacy memory service", arguments: [
                    "id": .init(kind: .string, isRequired: true), "scope": .init(kind: .string)
                ], permission: .workspaceMutation),
            ]) { call, _ in
                try await ToolMutationPresentationContext.withCall(identifier: call.id, toolName: call.name) {
                    try await toolbox.typedDispatch(name: call.name, arguments: call.arguments)
                }
            }
            let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
            return await runtime.execute(call,
                context: .init(taskID: UUID(), workspaceRoot: root, permissionProfile: [.workspaceMutation]),
                maximumAttempts: 1)
        }
        func close() throws {
            XCTAssertNil(approvalError)
            try store.shutdown()
            // Retain owned files until the host and all SwiftData owners join.
        }
    }

    func testLegacyMemoryServiceBindsActualCallIDAndPreparedStorageBeforeIndependentCommit() async throws {
        let f = try Fixture(storage: .local)
        let call = AgentRuntime.ToolCall(name: "remember", arguments: ["fact": .string("  Cafe\u{301}\nsecond  "), "scope": .string("personal")])
        let result = try await f.run(call)
        XCTAssertEqual(result.outcomeKind, .succeeded)
        XCTAssertTrue(result.providerWasInvoked)
        XCTAssertEqual(result.callID, call.id)
        let fact = try XCTUnwrap(f.facts().first)
        XCTAssertEqual(fact.text, "Café\nsecond")
        XCTAssertEqual(fact.origin, .agentTool(threadID: f.chat.id, callID: call.id))
        XCTAssertEqual(f.preparedRemember.first?.callID, call.id)
        XCTAssertEqual(f.approvals.count, 1)
        XCTAssertTrue(f.approvals[0].1.contains("Storage: Local memory (saved on this Mac)"))
        XCTAssertTrue(f.approvals[0].1.contains("Café\\nsecond"))
        XCTAssertEqual(f.legacyApprovals, 0)
        XCTAssertEqual(f.committedNotifications, 1)
        let reader = try ChatStore(localStoreURL: f.root.appendingPathComponent("Chats.store"))
        let readChat = try XCTUnwrap(reader.threads.first { $0.id == f.chat.id })
        XCTAssertEqual(try reader.structuredMemoryFacts.list(reader.memoryFactAccess(for: readChat, scope: .personal)), [fact])
        try reader.shutdown(); try f.close()
    }

    func testDedupUsesTwoIndividualApprovalsButOnlyOneCommittedChangeNotification() async throws {
        let f = try Fixture()
        let first = AgentRuntime.ToolCall(name: "remember", arguments: ["fact": .string("same fact"), "scope": .string("personal")])
        let result1 = try await f.run(first)
        XCTAssertEqual(result1.outcomeKind, .succeeded)
        let initial = try XCTUnwrap(f.facts().first)
        let result2 = try await f.run(.init(name: "remember", arguments: first.arguments))
        XCTAssertEqual(result2.outcomeKind, .succeeded)
        XCTAssertTrue(result2.content.contains("no memory changed"))
        XCTAssertEqual(try f.facts(), [initial])
        XCTAssertEqual(f.approvals.count, 2)
        XCTAssertEqual(f.rememberCommits, 2)
        XCTAssertEqual(f.committedNotifications, 1)
        XCTAssertEqual(f.legacyApprovals, 0)
        try f.close()
    }

    func testDeniedRememberAndForgetNeverCommitOrNotify() async throws {
        let f = try Fixture()
        let fact = try f.store.structuredMemoryFacts.remember("retained", access: f.access(), origin: .manual).fact
        f.answer = false
        let remember = try await f.run(.init(name: "remember", arguments: ["fact": .string("denied"), "scope": .string("personal")]))
        let forget = try await f.run(.init(name: "forget", arguments: ["id": .string(fact.id.uuidString), "scope": .string("personal")]))
        XCTAssertEqual(remember.outcomeKind, .declined)
        XCTAssertEqual(forget.outcomeKind, .declined)
        XCTAssertEqual(f.preparedRemember.count, 1)
        XCTAssertEqual(f.preparedForget.first?.fact, fact)
        XCTAssertEqual(f.rememberCommits + f.forgetCommits, 0)
        XCTAssertEqual(f.committedNotifications, 0)
        XCTAssertEqual(try f.facts(), [fact])
        try f.close()
    }

    func testRememberStorageABAWhileAwaitingApprovalCannotRefreshCapturedAccess() async throws {
        let f = try Fixture()
        f.onApproval = {
            try f.store.setMemoryFactStorage(.local, for: f.chat)
            try f.store.setMemoryFactStorage(.session, for: f.chat)
        }
        let result = try await f.run(.init(name: "remember", arguments: ["fact": .string("stale approval"), "scope": .string("personal")]))
        XCTAssertEqual(result.outcomeKind, .conflict)
        XCTAssertNotEqual(f.preparedRemember.first?.access, try f.access())
        XCTAssertEqual(f.rememberCommits, 1)
        XCTAssertEqual(f.committedNotifications, 0)
        XCTAssertTrue(try f.facts().isEmpty)
        try f.close()
    }

    func testForgetTextABAUsesOriginalRevisionAndKeepsRestoredText() async throws {
        let f = try Fixture(storage: .local)
        let original = try f.store.structuredMemoryFacts.remember("A", access: f.access(), origin: .manual).fact
        f.onApproval = {
            let changed = try f.store.structuredMemoryFacts.update(id: original.id,
                expectedRevision: original.revision, text: "B", access: f.access()).fact
            _ = try f.store.structuredMemoryFacts.update(id: changed.id,
                expectedRevision: changed.revision, text: "A", access: f.access())
        }
        let result = try await f.run(.init(name: "forget", arguments: ["id": .string(original.id.uuidString), "scope": .string("personal")]))
        XCTAssertEqual(result.outcomeKind, .conflict)
        XCTAssertEqual(f.preparedForget.first?.fact, original)
        let remaining = try XCTUnwrap(f.facts().first)
        XCTAssertEqual(remaining.text, original.text)
        XCTAssertNotEqual(remaining.revision, original.revision)
        XCTAssertEqual(f.forgetCommits, 1)
        XCTAssertEqual(f.committedNotifications, 0)
        try f.close()
    }

    func testForgetStorageABAUsesCapturedAccessEvenWithUnchangedFactRevision() async throws {
        let f = try Fixture(storage: .local)
        let original = try f.store.structuredMemoryFacts.remember("durable", access: f.access(), origin: .manual).fact
        f.onApproval = {
            try f.store.setMemoryFactStorage(.session, for: f.chat)
            try f.store.setMemoryFactStorage(.local, for: f.chat)
        }
        let result = try await f.run(.init(name: "forget", arguments: ["id": .string(original.id.uuidString), "scope": .string("personal")]))
        XCTAssertEqual(result.outcomeKind, .conflict)
        XCTAssertEqual(try f.facts(), [original])
        XCTAssertNotEqual(f.preparedForget.first?.access, try f.access())
        XCTAssertEqual(f.committedNotifications, 0)
        try f.close()
    }

    func testMissingOrWrongDispatchIdentityRefusesBeforePreparationOrApproval() async throws {
        let f = try Fixture()
        let toolbox = f.toolbox()
        let args: [String: JSONValue] = ["fact": .string("must refuse"), "scope": .string("personal")]
        let unbound = try await toolbox.typedDispatch(name: "remember", arguments: args)
        let wrong = try await ToolMutationPresentationContext.withCall(identifier: UUID(), toolName: "forget") {
            try await toolbox.typedDispatch(name: "remember", arguments: args)
        }
        XCTAssertEqual(unbound.kind, .policyRejected)
        XCTAssertEqual(wrong.kind, .policyRejected)
        XCTAssertTrue(f.preparedRemember.isEmpty)
        XCTAssertTrue(f.approvals.isEmpty)
        XCTAssertEqual(f.rememberCommits, 0)
        XCTAssertTrue(try f.facts().isEmpty)
        try f.close()
    }

    func testCancellationDuringApprovalRefusesCommitAfterPositiveAnswer() async throws {
        let f = try Fixture()
        f.onApproval = { withUnsafeCurrentTask { $0?.cancel() } }
        let toolbox = f.toolbox()
        let child = Task {
            do {
                _ = try await ToolMutationPresentationContext.withCall(identifier: UUID(), toolName: "remember") {
                    try await toolbox.typedDispatch(name: "remember", arguments: ["fact": .string("cancelled"), "scope": .string("personal")])
                }
                return false
            } catch is CancellationError { return true }
            catch { return false }
        }
        let cancelled = await child.value
        XCTAssertTrue(cancelled)
        XCTAssertEqual(f.approvals.count, 1)
        XCTAssertEqual(f.rememberCommits, 0)
        XCTAssertEqual(f.committedNotifications, 0)
        XCTAssertTrue(try f.facts().isEmpty)
        try f.close()
    }

    func testFailedDurableCommitCannotNotifyOrLeaveFactForLaterSave() async throws {
        let f = try Fixture(storage: .local)
        f.store.persistence.simulateSaveFailure(operation: "save structured memory create")
        let result = try await f.run(.init(name: "remember", arguments: ["fact": .string("failed create"), "scope": .string("personal")]))
        XCTAssertEqual(result.outcomeKind, .failed)
        XCTAssertEqual(f.committedNotifications, 0)
        XCTAssertTrue(try f.facts().isEmpty)
        try f.store.saveLocalChanges()
        let reader = try ChatStore(localStoreURL: f.root.appendingPathComponent("Chats.store"))
        let chat = try XCTUnwrap(reader.threads.first { $0.id == f.chat.id })
        XCTAssertTrue(try reader.structuredMemoryFacts.list(reader.memoryFactAccess(for: chat, scope: .personal)).isEmpty)
        try reader.shutdown(); try f.close()
    }

    func testLegacyInjectedInitializerKeepsItsOriginalApprovalAndNoPreparedBypass() async throws {
        let f = try Fixture()
        let legacyID = UUID()
        let legacy = StructuredMemoryToolService(remember: { _, _, _ in legacyID },
            fact: { _, _, _ in "legacy" }, forget: { _, _, _, _ in },
            onCommittedMutation: { f.committedNotifications += 1 })
        let result = try await f.toolbox(legacy).typedDispatch(name: "remember",
            arguments: ["fact": .string("legacy"), "scope": .string("personal")])
        XCTAssertEqual(result.kind, .succeeded)
        XCTAssertEqual(f.legacyApprovals, 1)
        XCTAssertEqual(f.committedNotifications, 1)
        do {
            _ = try await f.service().remember("cannot bypass", .personal, nil)
            XCTFail("Prepared service exposed a legacy mutation entrypoint")
        } catch { }
        XCTAssertTrue(try f.facts().isEmpty)
        try f.close()
    }
}
#endif
