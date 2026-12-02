import Foundation
import MLXLMCommon
import SwiftData
import XCTest
@testable import LLMini

final class WorkspaceDeletedDuringRunTests: XCTestCase {
    private actor PassLog {
        var passes = 0
        var lastToolResults: [String] = []

        func next(lastToolResult: String?) -> Int {
            passes += 1
            if let lastToolResult { lastToolResults.append(lastToolResult) }
            return passes
        }

        func snapshot() -> (Int, [String]) { (passes, lastToolResults) }
    }

    @MainActor
    private func makeRun(
        name: String,
        call: @escaping @Sendable (_ pass: Int, _ workspace: URL) -> ToolCall?,
        beforePass: @escaping @Sendable (_ pass: Int, _ workspace: URL) -> Void = { _, _ in }
    ) throws -> (ChatController, RuntimeCoordinator, ChatThread, URL, PassLog, (SwiftData.ModelContainer, SwiftData.ModelContext)) {
        let workspace = TestFixtureDirectory.root
            .appendingPathComponent("LLMini-Deleted-\(name)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        try Data("workspace note".utf8).write(to: workspace.appendingPathComponent("note.txt"))

        let thread = ChatThread()
        thread.agentMode = true
        thread.projectPath = workspace.path
        thread.workspaceAccessMode = .fullAccessAndCommands
        thread.agentInstructionsEnabled = false
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = false
        thread.thinkingEnabled = false
        let container = try TemporaryChatStore.makeContainer()
        let context = SwiftData.ModelContext(container)
        context.insert(thread)
        try context.save()

        let engine = LLMEngine()
        engine._installLoadedMetadataForTesting(
            DiscoveredModel(name: "Deleted folder fixture", inspection: ModelPackageInspection(
                canonicalURL: URL(fileURLWithPath: "/tmp/llmini-deleted-folder-model", isDirectory: true),
                format: .mlxSafetensors, architecture: "qwen3", kind: .llm,
                capabilities: .init(visionInput: .unknown, toolCalling: .declared),
                weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [],
                preOpensThinking: false, directEntryCount: 1, isModelPackage: true)),
            tokensPerSecond: 1, simulatesLoadedContainer: true
        )
        let log = PassLog()
        engine._installMLXFullHistoryTestingRuntime { _, messages, _ in
            // Copy only the text this log needs while SDK messages remain on
            // their owning actor; no mutable message/media graph is sent out.
            let lastToolResult = messages.last(where: { $0.role == .tool })
                .map { String($0.content.prefix(300)) }
            let pass = await log.next(lastToolResult: lastToolResult)
            beforePass(pass, workspace)
            let toolCall = call(pass, workspace)
            return AsyncThrowingStream { continuation in
                if let toolCall {
                    continuation.yield(.toolCall(toolCall))
                } else {
                    continuation.yield(.chunk("Finished."))
                }
                continuation.yield(.info(GenerateCompletionInfo(
                    promptTokenCount: 8, generationTokenCount: 4,
                    promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
                continuation.finish()
            }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        return (ChatController(), runtime, thread, workspace, log, (container, context))
    }

    private static func call(_ name: String, _ arguments: [String: JSONValue] = [:]) -> ToolCall {
        ToolCall(function: .init(name: name, arguments: arguments), id: UUID().uuidString)
    }

    /// A model that keeps working after its folder vanished: distinct reads,
    /// listings and terminal commands, never repeating the same call.
    private static func wanderingCall(pass: Int) -> ToolCall {
        switch pass % 4 {
        case 0: call("list_files", ["path": .string(".")])
        case 1: call("read_file", ["path": .string("note.txt"), "start_line": .int(pass)])
        case 2: call("search_code", ["query": .string("note \(pass)")])
        default: call("terminal", ["command": .string("ls -la && echo pass \(pass)")])
        }
    }

    @MainActor
    private func report(
        _ label: String, controller: ChatController, thread: ChatThread, log: PassLog,
        startedAt: ContinuousClock.Instant
    ) async -> String {
        let (passes, results) = await log.snapshot()
        let record = thread.runRecords.sorted { $0.createdAt < $1.createdAt }.last
        var lines = [
            "[\(label)] active=\(controller.isActive(thread: thread)) passes=\(passes) elapsed=\(startedAt.duration(to: .now))",
            "status=\(record?.status.rawValue ?? "nil") lastError=\(record?.lastError ?? "nil")",
        ]
        for (index, result) in results.enumerated() {
            lines.append("  tool result before pass \(index + 2): \(result.replacingOccurrences(of: "\n", with: " | "))")
        }
        let text = lines.joined(separator: "\n")
        print(text)
        return text
    }

    @MainActor
    func testFolderDeletedByTheUserEndsTheRunAtTheNextToolCall() async throws {
        let (controller, runtime, thread, workspace, log, store) = try makeRun(
            name: "user",
            call: { pass, _ in pass <= 40 ? Self.wanderingCall(pass: pass) : nil },
            beforePass: { pass, workspace in
                if pass == 3 { try? FileManager.default.removeItem(at: workspace) }
            }
        )
        defer { withExtendedLifetime(store) {}; try? FileManager.default.removeItem(at: workspace) }
        let startedAt = ContinuousClock.now
        XCTAssertTrue(controller.send(prompt: "Inspect the workspace and summarize it", images: [], videos: [],
                                      docs: [], thread: thread, runtime: runtime))
        for _ in 0..<1_000 where controller.isActive(thread: thread) {
            try? await Task.sleep(nanoseconds: 10_000_000)
        }
        let natural = await report("user-natural", controller: controller, thread: thread, log: log, startedAt: startedAt)
        if controller.isActive(thread: thread) {
            let stopAt = ContinuousClock.now
            _ = controller.stop(using: runtime)
            for _ in 0..<1_000 where controller.isActive(thread: thread) {
                try? await Task.sleep(nanoseconds: 10_000_000)
            }
            _ = await report("user-after-stop \(stopAt.duration(to: .now))", controller: controller,
                             thread: thread, log: log, startedAt: startedAt)
        }
        XCTAssertFalse(controller.isActive(thread: thread), natural)
        let (passes, _) = await log.snapshot()
        // Deleted before pass 3: that pass's call ends the run, no pass follows.
        XCTAssertEqual(passes, 3, "a vanished folder must end the run, not feed the model errors\n\(natural)")
        let record = try XCTUnwrap(thread.runRecords.first)
        XCTAssertEqual(record.status, .failed, natural)
        XCTAssertEqual(record.lastError, ToolExecutionError.workspaceFolderRemoved(
            path: try XCTUnwrap(record.runtimeState?.workspaceRootBindingStorage?.path), byAgentTool: nil
        ).errorDescription, natural)
    }

    @MainActor
    func testFolderDeletedByTheAgentsOwnCommandEndsTheRun() async throws {
        let (controller, runtime, thread, workspace, log, store) = try makeRun(
            name: "agent",
            call: { pass, workspace in
                if pass == 2 {
                    // Full access refuses `rm -rf '<project>'` itself (harness
                    // step 6); a path the guard cannot read still goes through,
                    // and its end of the run is what this test is about.
                    return Self.call("terminal", ["command": .string("target='\(workspace.path)'; rm -rf \"$target\"")])
                }
                return pass <= 40 ? Self.wanderingCall(pass: pass) : nil
            }
        )
        defer { withExtendedLifetime(store) {}; try? FileManager.default.removeItem(at: workspace) }
        let startedAt = ContinuousClock.now
        XCTAssertTrue(controller.send(prompt: "Delete this project folder", images: [], videos: [],
                                      docs: [], thread: thread, runtime: runtime))
        for _ in 0..<1_000 where controller.isActive(thread: thread) {
            try? await Task.sleep(nanoseconds: 10_000_000)
        }
        let natural = await report("agent-natural", controller: controller, thread: thread, log: log, startedAt: startedAt)
        if controller.isActive(thread: thread) {
            let stopAt = ContinuousClock.now
            _ = controller.stop(using: runtime)
            for _ in 0..<1_000 where controller.isActive(thread: thread) {
                try? await Task.sleep(nanoseconds: 10_000_000)
            }
            _ = await report("agent-after-stop \(stopAt.duration(to: .now))", controller: controller,
                             thread: thread, log: log, startedAt: startedAt)
        }
        XCTAssertFalse(controller.isActive(thread: thread), natural)
        XCTAssertFalse(FileManager.default.fileExists(atPath: workspace.path), natural)
        let (passes, _) = await log.snapshot()
        XCTAssertEqual(passes, 2, "no model pass after the Agent removed its own folder\n\(natural)")
        let record = try XCTUnwrap(thread.runRecords.first)
        XCTAssertEqual(record.lastError, ToolExecutionError.workspaceFolderRemoved(
            path: try XCTUnwrap(record.runtimeState?.workspaceRootBindingStorage?.path), byAgentTool: "terminal"
        ).errorDescription, natural)
    }
}
