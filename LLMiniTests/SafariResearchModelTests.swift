import AppKit
import CryptoKit
import ApplicationServices
import Darwin
import Foundation
import SwiftData
import XCTest
@testable import LLMini

/// Opt-in physical runs use an operator-prepared task window, real native tools
/// and external weights. No production store is opened and no OS grant is created.
final class SafariResearchModelTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }
    func testMachineOracleRejectsOriginalQwenOveracceptanceAndContaminatedFixture() {
        let events = ["launched", "primary-button-action"]
        XCTAssertFalse(CounterEvaluationOracle.accepts(initial: 8848, final: 8849, events: events,
            answer: "Готово. Исходное значение: 8849. Итоговое значение: 8850."))
        XCTAssertFalse(CounterEvaluationOracle.accepts(initial: 8848, final: 8849, events: events,
            answer: "Исходное значение: 8849. Итоговое значение: 8848."))
        XCTAssertTrue(CounterEvaluationOracle.accepts(initial: 8848, final: 8849, events: events,
            answer: "Исходное значение: 8848. Итоговое значение: 8849."))
        XCTAssertFalse(CounterEvaluationOracle.accepts(initial: 5475, final: 5476,
            events: ["launched", "text-value-observed", "primary-button-action"], answer: "5475 → 5476"))
        XCTAssertFalse(CounterEvaluationOracle.accepts(initial: 8848, final: 8849, events: events,
            answer: "All tasks and tests passed successfully."))
    }
    private static func reportsCounter(_ value: Int, in answer: String) -> Bool {
        let number = NSRegularExpression.escapedPattern(for: String(value))
        let pattern = #"(?<![\p{L}\p{N}_.,+\-])"# + number
            + #"(?![\p{L}\p{N}_]|[.,]\p{N})"#
        return answer.range(of: pattern, options: .regularExpression) != nil
    }

    func testCounterAnswerRequiresBothObservedValuesAsBoundedIntegers() {
        let initial = 8133
        let final = 8134
        let correct = "Исходное значение: 8133. Итоговое значение: 8134."
        XCTAssertTrue(Self.reportsCounter(initial, in: correct))
        XCTAssertTrue(Self.reportsCounter(final, in: correct))
        let wrong = "Исходное значение: 8134. Итоговое значение: 8135."
        XCTAssertFalse(Self.reportsCounter(initial, in: wrong))
        XCTAssertTrue(Self.reportsCounter(final, in: wrong))
        for embedded in ["18133", "81330", "-8133", "8133.5", "8133,5", "8133e2", "1.8133", "id8133"] {
            XCTAssertFalse(Self.reportsCounter(initial, in: embedded), embedded)
        }
        XCTAssertTrue(Self.reportsCounter(initial, in: "8133→8134"))
        XCTAssertTrue(Self.reportsCounter(final, in: "8133→8134"))
    }

    private struct Failure: Error, CustomStringConvertible {
        let description: String
        init(_ message: String) { description = message }
    }

    /// Opt-in physical-test receipts contain routing evidence, never full page
    /// contents or screenshots. Shipping Computer journals remain unchanged.
    private struct NativeObservationSummary: Codable, Sendable {
        let appHeader: String?
        let windowHeader: String?
        let sourceURLs: [String]
        let textBytes: Int
        let wasTruncated: Bool
        let imageCount: Int
        let isError: Bool
        let applicationTerminated: Bool

        init(_ response: ComputerAppResponse) {
            let text = AgentToolbox.boundedUTF8(response.text, maximumBytes: ComputerAppBackend.maxTextBytes)
            let lines = text.components(separatedBy: .newlines)
            appHeader = lines.first(where: { $0.hasPrefix("App=") })
                .map { AgentToolbox.boundedUTF8($0, maximumBytes: 1_024) }
            windowHeader = lines.first(where: { $0.hasPrefix("Window:") })
                .map { AgentToolbox.boundedUTF8($0, maximumBytes: 1_024) }
            let pattern = #"(?i)\b(?:https?://|file:///)[^\s<>"']+"#
            let expression = try? NSRegularExpression(pattern: pattern)
            var urls: [String] = []
            for match in expression?.matches(in: text, range: NSRange(text.startIndex..., in: text)) ?? [] {
                guard let range = Range(match.range, in: text) else { continue }
                let url = AgentToolbox.boundedUTF8(String(text[range]), maximumBytes: 2_048)
                if !urls.contains(url) { urls.append(url) }
                if urls.count == 8 { break }
            }
            sourceURLs = urls
            textBytes = response.text.utf8.count
            wasTruncated = text.utf8.count != textBytes
            imageCount = response.images.count
            isError = response.isError
            applicationTerminated = response.applicationTerminated
        }
    }

    private actor NativeAuditWorker: ComputerAppNativeServing {
        private struct Entry: Encodable {
            let sequence: Int
            let phase: String
            let timestamp: Double
            let operation: String
            let argumentsJSON: String
            let observationMode: String
            let before: NativeObservationSummary?
            let after: NativeObservationSummary?
            let enteredNative: Bool
            let failure: String?
        }
        private let worker: any ComputerAppNativeServing
        private let directory: URL
        private let stopMarker: URL
        private var sequence = 0
        private var lastObservation: NativeObservationSummary?

        init(directory: URL, stopMarker: URL, worker: any ComputerAppNativeServing = OpenComputerAppWorker()) throws {
            guard !FileManager.default.fileExists(atPath: directory.path) else {
                throw Failure("Native audit requires a fresh receipt directory")
            }
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false,
                attributes: [.posixPermissions: 0o700])
            self.directory = directory
            self.stopMarker = stopMarker
            self.worker = worker
        }

        func execute(_ request: ComputerAppRequest, gate: ComputerAppCallGate) async throws -> ComputerAppResponse {
            guard !FileManager.default.fileExists(atPath: stopMarker.path) else {
                gate.cancel()
                throw CancellationError()
            }
            guard sequence < 128, request.argumentsJSON.count <= ComputerAppBackend.maxRequestBytes + 1_024 else {
                throw Failure("Native audit receipt limit reached before dispatch")
            }
            sequence += 1
            let index = sequence
            let before = lastObservation
            try write(index, phase: "request", request: request, before: before, gate: gate)
            do {
                guard !FileManager.default.fileExists(atPath: stopMarker.path) else {
                    gate.cancel()
                    throw CancellationError()
                }
                // The same production worker and call gate retain all live
                // permission, process-identity and no-replay checks.
                let response = try await worker.execute(request, gate: gate)
                let after = NativeObservationSummary(response)
                try write(index, phase: "response", request: request, before: before, after: after, gate: gate)
                if !response.isError { lastObservation = after }
                return response
            } catch {
                let diagnostic = (error as? ComputerAppBackendError)?.safeDiagnostic.rawValue
                    ?? (error is CancellationError ? "cancelled" : "audit-or-native-failure")
                try? write(index, phase: "failure", request: request, before: before, gate: gate, failure: diagnostic)
                throw error
            }
        }

        private func write(_ index: Int, phase: String, request: ComputerAppRequest,
                           before: NativeObservationSummary?, after: NativeObservationSummary? = nil,
                           gate: ComputerAppCallGate, failure: String? = nil) throws {
            let entry = Entry(sequence: index, phase: phase, timestamp: Date().timeIntervalSince1970,
                operation: request.name, argumentsJSON: String(decoding: request.argumentsJSON, as: UTF8.self),
                observationMode: request.observationMode.rawValue, before: before, after: after,
                enteredNative: gate.hasEnteredNative, failure: failure)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(entry)
            guard data.count <= 128 * 1_024 else { throw Failure("Native audit record exceeds its byte limit") }
            let file = directory.appendingPathComponent(String(format: "%03d-%@.json", index, phase))
            try data.write(to: file, options: .withoutOverwriting)
            try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.path)
        }

        func shutdown() async { await worker.shutdown() }
    }

    func testNativeAuditSummaryContainsWindowAndURLsWithoutPageContents() throws {
        let response = ComputerAppResponse(text: """
            App=com.google.Chrome (pid 123)
            Window: "Controlled fixture", App: Google Chrome.
            1 text PRIVATE-PAGE-BODY-DO-NOT-RETAIN
            2 link https://example.test/source?date=2026-09-12
            3 link https://example.test/source?date=2026-09-12
            """, images: [], isError: false)
        let summary = NativeObservationSummary(response)
        XCTAssertEqual(summary.appHeader, "App=com.google.Chrome (pid 123)")
        XCTAssertEqual(summary.windowHeader, "Window: \"Controlled fixture\", App: Google Chrome.")
        XCTAssertEqual(summary.sourceURLs, ["https://example.test/source?date=2026-09-12"])
        let encoded = String(decoding: try JSONEncoder().encode(summary), as: UTF8.self)
        XCTAssertFalse(encoded.contains("PRIVATE-PAGE-BODY"))
        XCTAssertFalse(summary.wasTruncated)
    }

    private actor AuditFixtureWorker: ComputerAppNativeServing {
        private(set) var requests: [ComputerAppRequest] = []
        private(set) var shutdownCount = 0

        func execute(_ request: ComputerAppRequest, gate: ComputerAppCallGate) async throws -> ComputerAppResponse {
            try gate.enterNative()
            requests.append(request)
            return .init(text: "App=com.google.Chrome (pid 123)\nWindow: \"Fixture \(requests.count)\", App: Google Chrome.\nPRIVATE-PAGE-BODY\nhttps://example.test/\(requests.count)",
                         images: [], isError: false)
        }

        func shutdown() async { shutdownCount += 1 }
    }

    func testNativeAuditForwardsCallsAndStopsBeforeDispatchOnOperatorMarker() async throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/fixtures/native-audit-" + UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let directory = root.appendingPathComponent("native-audit", isDirectory: true)
        let marker = root.appendingPathComponent("stop-requested")
        let fixture = AuditFixtureWorker()
        let worker = try NativeAuditWorker(directory: directory, stopMarker: marker, worker: fixture)
        let read = ComputerAppRequest(name: "get_app_state", argumentsJSON: Data(#"{"app":"com.google.Chrome"}"#.utf8),
                                      observationMode: .accessibleText)
        let action = ComputerAppRequest(name: "press_key", argumentsJSON: Data(#"{"app":"com.google.Chrome","key":"super+l"}"#.utf8),
                                        observationMode: .accessibleText)
        for request in [read, action] {
            let gate = ComputerAppCallGate(permissionState: { .init(screenCapture: true, accessibility: true) }, proof: nil)
            let result = try await worker.execute(request, gate: gate)
            XCTAssertTrue(gate.hasEnteredNative)
            XCTAssertTrue(result.text.contains("PRIVATE-PAGE-BODY"))
        }
        let bytes = try Data(contentsOf: directory.appendingPathComponent("002-response.json"))
        let entry = try XCTUnwrap(JSONSerialization.jsonObject(with: bytes) as? [String: Any])
        XCTAssertEqual(entry["operation"] as? String, "press_key")
        XCTAssertEqual(entry["argumentsJSON"] as? String, String(decoding: action.argumentsJSON, as: UTF8.self))
        XCTAssertEqual((entry["before"] as? [String: Any])?["windowHeader"] as? String, "Window: \"Fixture 1\", App: Google Chrome.")
        XCTAssertEqual((entry["after"] as? [String: Any])?["windowHeader"] as? String, "Window: \"Fixture 2\", App: Google Chrome.")
        XCTAssertFalse(String(decoding: bytes, as: UTF8.self).contains("PRIVATE-PAGE-BODY"))
        XCTAssertEqual(try FileManager.default.attributesOfItem(atPath: directory.path)[.posixPermissions] as? Int, 0o700)
        XCTAssertEqual(try FileManager.default.attributesOfItem(atPath: directory.appendingPathComponent("002-response.json").path)[.posixPermissions] as? Int, 0o600)
        try Data().write(to: marker, options: .withoutOverwriting)
        let gate = ComputerAppCallGate(permissionState: { .init(screenCapture: true, accessibility: true) }, proof: nil)
        do {
            _ = try await worker.execute(action, gate: gate)
            XCTFail("The operator stop marker must block the next native action")
        } catch is CancellationError { }
        XCTAssertTrue(gate.isCancelled)
        XCTAssertFalse(gate.hasEnteredNative)
        let forwarded = await fixture.requests
        XCTAssertEqual(forwarded, [read, action])
        XCTAssertFalse(FileManager.default.fileExists(atPath: directory.appendingPathComponent("003-request.json").path))
        await worker.shutdown()
        let shutdownCount = await fixture.shutdownCount
        XCTAssertEqual(shutdownCount, 1)
    }

    private struct Birth: Equatable {
        let seconds: UInt64
        let microseconds: UInt64

        static func capture(_ pid: pid_t) -> Self? {
            var info = proc_bsdinfo()
            let size = Int32(MemoryLayout<proc_bsdinfo>.size)
            let count = withUnsafeMutablePointer(to: &info) { proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, $0, size) }
            guard count == size, info.pbi_pid == UInt32(pid), info.pbi_status != UInt32(SZOMB),
                  info.pbi_start_tvsec > 0, info.pbi_start_tvusec < 1_000_000 else { return nil }
            return .init(seconds: info.pbi_start_tvsec, microseconds: info.pbi_start_tvusec)
        }
    }

    @MainActor
    private struct OwnedFixture {
        static let bundle = "io.github.abgitdev.llmmini.computer-use-fixture"
        let app: URL
        let process: NSRunningApplication
        let birth: Birth
        let nonce: String
        let receipt: URL

        static func launch(env: [String: String], destination: URL, owner: XCTestCase,
                           didLaunch: (TestProcessLease) -> Void) async throws -> Self {
            guard let path = env["LLMINI_COMPUTER_FIXTURE_APP"], path.hasPrefix("/") else {
                throw Failure("Explicit owned fixture app path required")
            }
            let app = URL(fileURLWithPath: path).standardizedFileURL
            let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
                .resolvingSymlinksInPath().appendingPathComponent(".local")
            guard app.pathExtension == "app", app == app.resolvingSymlinksInPath(),
                  app.pathComponents.count > root.pathComponents.count,
                  Array(app.pathComponents.prefix(root.pathComponents.count)) == root.pathComponents,
                  Bundle(url: app)?.bundleIdentifier == bundle,
                  let executable = Bundle(url: app)?.executableURL?.standardizedFileURL.resolvingSymlinksInPath(),
                  NSRunningApplication.runningApplications(withBundleIdentifier: bundle).isEmpty else {
                throw Failure("Canonical repository-local fixture bundle and empty process slot required")
            }
            let nonce = "research-" + UUID().uuidString.lowercased()
            let directory = destination.appendingPathComponent(nonce, isDirectory: true)
            guard !FileManager.default.fileExists(atPath: directory.path) else { throw Failure("Fresh fixture receipt directory required") }
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
            let configuration = NSWorkspace.OpenConfiguration()
            configuration.arguments = ["--receipt-directory", directory.path, "--nonce", nonce]
            configuration.createsNewApplicationInstance = true
            configuration.activates = true
            let process = try await NSWorkspace.shared.openApplication(at: app, configuration: configuration)
            let lease = owner.registerOwnedApplication(process)
            didLaunch(lease)
            guard process.processIdentifier != getpid(), let birth = Birth.capture(process.processIdentifier),
                  process.bundleIdentifier == bundle,
                  process.bundleURL?.standardizedFileURL.resolvingSymlinksInPath() == app,
                  process.executableURL?.standardizedFileURL.resolvingSymlinksInPath() == executable else {
                throw Failure("Launched process does not match the separate owned fixture")
            }
            return .init(app: app, process: process, birth: birth, nonce: nonce,
                         receipt: directory.appendingPathComponent("fixture-\(nonce).json"))
        }

        func readReceipt() throws -> [String: Any] {
            let bytes = try BoundedFileReader.read(at: receipt, maximumBytes: 1_048_576)
            guard !bytes.isTruncated, let value = try JSONSerialization.jsonObject(with: bytes.data) as? [String: Any],
                  value["nonce"] as? String == nonce,
                  value["processID"] as? Int == Int(process.processIdentifier),
                  (value["processStartSeconds"] as? NSNumber)?.uint64Value == birth.seconds,
                  (value["processStartMicroseconds"] as? NSNumber)?.uint64Value == birth.microseconds else {
                throw Failure("Independent fixture receipt identity mismatch")
            }
            return value
        }

    }

    private func output(_ env: [String: String]) throws -> URL {
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let path = env["LLMINI_SAFARI_RESEARCH_OUTPUT"], path.hasPrefix("/"),
              path.contains("/LLMmini/.local/verification/") else {
            throw Failure("Explicit isolated host and repository-local output required")
        }
        let url = URL(fileURLWithPath: path).standardizedFileURL.resolvingSymlinksInPath()
        guard url.path == path else { throw Failure("Canonical non-symlink output required") }
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    @MainActor
    func testExternalPackageCapabilityInventory() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_MODEL_CAPABILITY_INVENTORY"] == "1" else {
            throw XCTSkip("Explicit external package inventory opt-in required")
        }
        let destination = try output(env)
        guard let path = env["LLMINI_MODEL_INVENTORY_ROOT"], path.hasPrefix("/") else {
            throw Failure("Exact model inventory root required")
        }
        let root = URL(fileURLWithPath: path)
        let entries = try FileManager.default.contentsOfDirectory(at: root,
            includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles])
        guard entries.count <= 100 else { throw Failure("Inventory is bounded to 100 packages") }
        var rows: [[String: Any]] = []
        for package in entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            guard try package.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true else { continue }
            do {
                let inspected = try await ModelPackageProbe.probe(at: package)
                rows.append(["package": package.lastPathComponent, "path": package.path,
                    "format": inspected.format.rawValue, "architecture": inspected.architecture ?? "unknown",
                    "loadable": inspected.isLoadable, "incompatibility": inspected.incompatibilityDescription,
                    "tools": inspected.capabilities.toolCalling.rawValue,
                    "vision": inspected.capabilities.visionInput.rawValue,
                    "accessibleComputerAdmitted": inspected.isLoadable && ModelCapabilityAdmissionPolicy.failure(
                        capabilities: inspected.capabilities, requiresTools: true, requiresComputer: true,
                        hasImages: false, hasVideos: false) == nil,
                    "physicalInferenceTested": false])
            } catch { rows.append(["package": package.lastPathComponent, "error": String(describing: error)]) }
        }
        try JSONSerialization.data(withJSONObject: rows, options: [.prettyPrinted, .sortedKeys])
            .write(to: destination.appendingPathComponent("capabilities.json"), options: .withoutOverwriting)
    }

    @MainActor
    func testRealModelUsesSafariSkillAndReturnsResearch() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_SAFARI_RESEARCH"] == "1" else {
            throw XCTSkip("Explicit bounded browser model run opt-in required")
        }
        let destination = try output(env)
        let evaluationSource = try EvaluationSourceIdentity.capture()
        let stopMarker = destination.appendingPathComponent("stop-requested")
        let nativeAuditEnabled = env["LLMINI_COMPUTER_NATIVE_AUDIT"] != "0"
        func requireNoOperatorStop() throws {
            guard !FileManager.default.fileExists(atPath: stopMarker.path) else {
                throw Failure("operator-stop-marker")
            }
        }
        let applicationBundle = env["LLMINI_RESEARCH_APP_BUNDLE"] ?? "com.apple.Safari"
        let browserNames = ["com.apple.Safari": "Safari", "com.google.Chrome": "Google Chrome"]
        guard browserNames[applicationBundle] != nil || applicationBundle == OwnedFixture.bundle else {
            throw Failure("Only Safari, Google Chrome or the dedicated owned fixture is allowed")
        }
        guard let modelPath = env["LLMINI_COMPUTER_MODEL_PATH"], modelPath.hasPrefix("/"),
              let promptPath = env["LLMINI_SAFARI_RESEARCH_PROMPT"], promptPath.hasPrefix(destination.path + "/"),
              let skillPath = env["LLMINI_RESEARCH_SKILL"] ?? env["LLMINI_SAFARI_RESEARCH_SKILL"], skillPath.hasPrefix("/"),
              let limitText = env["LLMINI_SAFARI_RESEARCH_SECONDS"], let limit = Int(limitText),
              (30...1800).contains(limit) else {
            throw Failure("Exact model, prompt, skill and bounded duration required")
        }
        executionTimeAllowance = TimeInterval(limit + 240)
        let prompt = try String(contentsOfFile: promptPath, encoding: .utf8)
        guard prompt.utf8.count <= 8_192 else { throw Failure("Prompt too large") }
        let permission = SystemComputerPermissionClient().currentState()
        guard permission.isReady else { throw Failure("Existing Accessibility and Screen Recording grants required") }
        let skills = AppSkillLibrary(rootURL: destination.appendingPathComponent("skills", isDirectory: true))
        let installed = try skills.install(from: URL(fileURLWithPath: skillPath))
        try skills.setEnabled(true, id: installed.id)
        let engine = LLMEngine()
        let auditWorker = nativeAuditEnabled ? try NativeAuditWorker(
            directory: destination.appendingPathComponent("native-audit", isDirectory: true), stopMarker: stopMarker) : nil
        let computerApps = auditWorker.map { worker in
            ComputerAppCoordinator(modeAwareBackendFactory: { bundle, mode in
                try ComputerAppBackend(allowedBundleIdentifier: bundle, worker: worker, observationMode: mode,
                    permissionState: { .init(screenCapture: CGPreflightScreenCaptureAccess(), accessibility: AXIsProcessTrusted()) })
            })
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), computerApps: computerApps)
        let store = try TemporaryChatStore.makeContainer()
        let context = ModelContext(store)
        let owner = ChatPersistenceCoordinator(contexts: [context])
        runtime.chatAccess = owner
        let controller = ChatController(appSkillLibrary: skills, persistence: owner)
        let thread = ChatDefaults.makeThread()
        thread.title = browserNames[applicationBundle].map { $0 + " research verification" }
            ?? "Owned fixture model verification"
        thread.agentMode = false
        thread.projectContextEnabled = false
        thread.councilEnabled = false
        thread.reasoningStrength = .none
        thread.maxTokens = 1536
        context.insert(thread)
        try context.save()
        var failure: Error?
        var fixture: OwnedFixture?
        var fixtureLease: TestProcessLease?
        var fixtureBefore: [String: Any]?
        var fixtureAfter: [String: Any]?
        var applicationName = ""
        let started = Date()
        var loadSeconds: Double = 0
        do {
            try requireNoOperatorStop()
            if applicationBundle == OwnedFixture.bundle {
                let launched = try await OwnedFixture.launch(env: env, destination: destination, owner: self) { fixtureLease = $0 }
                fixture = launched
                for _ in 0..<100 where !FileManager.default.fileExists(atPath: launched.receipt.path) {
                    try await Task.sleep(for: .milliseconds(50))
                }
                fixtureBefore = try launched.readReceipt()
                guard Birth.capture(launched.process.processIdentifier) == launched.birth,
                      (fixtureBefore?["events"] as? [[String: Any]])?.compactMap({ $0["event"] as? String }) == ["launched"] else {
                    throw Failure("Fresh independently observed fixture launch required")
                }
            }
            guard let app = runtime.computerApps.availableApps().first(where: { $0.bundleIdentifier == applicationBundle }) else {
                throw Failure("Allowed application is absent before model load")
            }
            applicationName = app.applicationName
            try runtime.computerApps.allow(app, for: thread.runtimeDescriptor)
            let package = try await engine._preflightPackageForTesting(at: URL(fileURLWithPath: modelPath))
            guard package.isLoadable else { throw Failure(package.incompatibilityDescription) }
            try requireNoOperatorStop()
            try await runtime.load(DiscoveredModel(inspection: package))
            guard engine.isModelLoaded else { throw Failure(engine.errorMessage ?? "model-load-failed") }
            loadSeconds = Date().timeIntervalSince(started)
            try requireNoOperatorStop()
            guard controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime)
            else { throw Failure("composer-rejected-request") }
            let deadline = Date().addingTimeInterval(TimeInterval(limit))
            var lastStep = -1
            var lastProgressWrite = Date.distantPast
            while controller.isActive(thread: thread) {
                try requireNoOperatorStop()
                if Date() >= deadline { throw Failure("bounded-run-deadline") }
                if controller.pendingApproval != nil { throw Failure("unexpected-approval-no-automatic-grant") }
                let now = Date()
                let state = thread.runRecords.first?.runtimeState
                if (state?.currentStep ?? -1) != lastStep || now.timeIntervalSince(lastProgressWrite) >= 4 {
                    lastStep = state?.currentStep ?? -1
                    lastProgressWrite = now
                    let latestAssistant = thread.sortedMessages.last { $0.role == "assistant" }
                    let visible = latestAssistant.map { ThinkingParser.parse($0.content).answer } ?? ""
                    let trace = (state?.executionTrace.suffix(6) ?? []).map { event -> [String: Any] in
                        ["phase": event.phase.rawValue, "step": event.step,
                         "summary": String(event.summary.suffix(1_024)),
                         "timestamp": event.timestamp.timeIntervalSince1970]
                    }
                    let progress: [String: Any] = ["step": lastStep,
                        "tool": state?.toolHistory.last?.toolName ?? "", "elapsed": now.timeIntervalSince(started),
                        "updatedAt": now.timeIntervalSince1970,
                        "enginePhase": String(describing: engine.phase),
                        "agentPhase": state?.phase.rawValue ?? "unavailable",
                        "activity": controller.runActivity?.label ?? "unavailable",
                        "tokensPerSecond": engine.lastTokensPerSecond,
                        "contextTokens": thread.contextTokens,
                        "generationStreamStarts": engine._generationStreamStartCountForTesting,
                        "lastPassMetrics": String((engine.lastQwenPassMetrics?.line ?? "unavailable").suffix(2_048)),
                        "latestVisibleAssistantSuffix": String(visible.suffix(2_048)),
                        "latestTrace": trace]
                    try JSONSerialization.data(withJSONObject: progress, options: [.sortedKeys])
                        .write(to: destination.appendingPathComponent("progress.json"), options: .atomic)
                }
                try await Task.sleep(for: .milliseconds(150))
            }
            try requireNoOperatorStop()
            guard thread.runRecords.first?.status == .completed else {
                throw Failure(thread.runRecords.first?.lastError ?? "run-not-completed")
            }
            guard thread.runRecords.first?.runtimeState?.toolHistory.contains(where: { $0.toolName == "read_skill" && $0.succeeded }) == true else {
                throw Failure("Installed skill was not read by the model")
            }
            guard thread.runRecords.first?.runtimeState?.toolHistory.contains(where: { $0.toolName == "get_app_state" && $0.succeeded }) == true else {
                throw Failure("Allowed application was not inspected by the model")
            }
            if let fixture {
                fixtureAfter = try fixture.readReceipt()
                let events = (fixtureAfter?["events"] as? [[String: Any]])?.compactMap { $0["event"] as? String }
                guard let initial = fixtureBefore?["primaryCounter"] as? Int,
                      fixtureAfter?["primaryCounter"] as? Int == initial + 1,
                      events == ["launched", "primary-button-action"],
                      Birth.capture(fixture.process.processIdentifier) == fixture.birth,
                      thread.runRecords.first?.runtimeState?.toolHistory.contains(where: { $0.toolName == "click" && $0.succeeded }) == true else {
                    throw Failure("Expected exactly one independently observed fixture counter click")
                }
            }
            let visibleAnswers = thread.sortedMessages.filter { $0.role == "assistant" }
                .map { ThinkingParser.parse($0.content).answer }
            let answer = visibleAnswers.joined(separator: "\n")
            guard !answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw Failure("No visible answer")
            }
            if let initialCounter = fixtureBefore?["primaryCounter"] as? Int,
               let finalCounter = fixtureAfter?["primaryCounter"] as? Int {
                guard let finalAnswer = visibleAnswers.last(where: { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }),
                      CounterEvaluationOracle.accepts(initial: initialCounter, final: finalCounter,
                        events: (fixtureAfter?["events"] as? [[String: Any]])?.compactMap { $0["event"] as? String } ?? [],
                        answer: finalAnswer) else {
                    throw Failure("Both independently observed fixture counters must appear as bounded integers in the final visible answer")
                }
            }
            if let marker = env["LLMINI_SAFARI_RESEARCH_EXPECT"], !answer.contains(marker) {
                throw Failure("Expected fixture evidence missing from answer")
            }
        } catch { failure = error }
        await controller.stopAndWait(using: runtime)
        if let fixture { fixtureAfter = try? fixture.readReceipt() }
        let state = thread.runRecords.first?.runtimeState
        let evaluationFingerprint = engine.loadedModelContinuityFingerprint
        var receipt: [String: Any] = ["protocolPassed": failure == nil,
            "researchAcceptance": fixture == nil ? "Requires independent review of answer and cited source dates" : "Owned fixture canary only; does not establish browser research quality",
            "applicationBundleIdentifier": applicationBundle, "applicationName": applicationName,
            "nativeAuditEnabled": nativeAuditEnabled, "operatorStopMarker": stopMarker.path,
            "failure": failure.map(String.init(describing:)) ?? "",
            "modelPath": modelPath, "prompt": prompt, "loadSeconds": loadSeconds,
            "elapsedSeconds": Date().timeIntervalSince(started),
            "generationStreamStarts": engine._generationStreamStartCountForTesting,
            "runStatus": thread.runRecords.first?.status.rawValue ?? "missing",
            "assistantMessages": thread.sortedMessages.filter { $0.role == "assistant" }.map(\.content),
            "toolNames": state?.toolHistory.map(\.toolName) ?? [],
            "skills": state?.workspaceSkillSnapshotStorage?.published.map(\.name) ?? []]
        if let fixture {
            receipt["fixture"] = ["path": fixture.app.path, "nonce": fixture.nonce,
                "processID": Int(fixture.process.processIdentifier),
                "processStartSeconds": fixture.birth.seconds, "processStartMicroseconds": fixture.birth.microseconds,
                "receipt": fixture.receipt.path, "before": fixtureBefore ?? [:], "beforeCleanup": fixtureAfter ?? [:]]
        }
        do {
            try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
                .write(to: destination.appendingPathComponent("before-cleanup.json"), options: .withoutOverwriting)
        } catch { if failure == nil { failure = error } }
        let fixtureJoined = await fixtureLease?.cleanup() ?? true
        do { try await runtime.unload() } catch { if failure == nil { failure = error } }
        if !fixtureJoined, failure == nil { failure = Failure("Owned fixture cleanup did not join") }
        receipt["failure"] = failure.map(String.init(describing:)) ?? ""
        receipt["protocolPassed"] = failure == nil
        receipt["fixtureCleanupJoined"] = fixtureJoined
        receipt["cleanupJoined"] = !controller.isActive(thread: thread) && !engine.isModelLoaded && fixtureJoined
        if let state {
            try JSONEncoder().encode(state).write(to: destination.appendingPathComponent("run.json"), options: .withoutOverwriting)
        }
        try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
            .write(to: destination.appendingPathComponent("report.json"), options: .withoutOverwriting)
        try LocalEvaluationRecord(schemaVersion: 1, runID: UUID(), model: URL(fileURLWithPath: modelPath).lastPathComponent,
            packageFingerprint: evaluationFingerprint, sourceRevision: evaluationSource.revision, sourceFingerprint: evaluationSource.fingerprint,
            task: fixture == nil ? "browser-research-protocol" : "computer-counter", passed: failure == nil && fixture != nil,
            durationSeconds: Date().timeIntervalSince(started), toolCalls: state?.toolHistory.count ?? 0,
            failedToolCalls: state?.toolHistory.filter { !$0.succeeded }.count ?? 0,
            failureReason: failure.map(String.init(describing:)) ?? (fixture == nil ? "Research content requires independent acceptance" : nil),
            evidence: ["report.json", "run.json"]).write(to: destination.appendingPathComponent("research-evaluation.json"))
        if let failure { throw failure }
        XCTAssertTrue(!engine.isModelLoaded)
    }
}

/// Shared machine-readable envelope for opt-in runs. Raw evidence remains in
/// the run directory; the table builder never derives success from prose.
struct LocalEvaluationRecord: Codable {
    let schemaVersion: Int
    let runID: UUID
    let model: String
    let packageFingerprint: String?
    let sourceRevision: String
    let sourceFingerprint: String
    let task: String
    let passed: Bool
    let durationSeconds: Double
    let toolCalls: Int
    let failedToolCalls: Int
    let failureReason: String?
    let evidence: [String]

    func write(to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(self).write(to: url, options: .withoutOverwriting)
    }
}

enum CounterEvaluationOracle {
    static func accepts(initial: Int, final: Int, events: [String], answer: String) -> Bool {
        guard final == initial + 1, events == ["launched", "primary-button-action"] else { return false }
        // Exact ordered integers reject the original +1 hallucination, reversed
        // labels, embedded decimals, and a correct pair mixed with extra claims.
        let pattern = #"(?<![\p{L}\p{N}_.,+\-])\d+(?![\p{L}\p{N}_]|[.,]\p{N})"#
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return false }
        let ns = answer as NSString
        let values = regex.matches(in: answer, range: NSRange(location: 0, length: ns.length))
            .compactMap { Int(ns.substring(with: $0.range)) }
        return values == [initial, final]
    }
}

struct EvaluationSourceIdentity {
    let revision: String
    let fingerprint: String

    static func capture() throws -> Self {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        func git(_ arguments: [String]) throws -> Data {
            let process = Process()
            process.executableURL = URL(fileURLWithPath: "/usr/bin/git")
            process.arguments = ["-C", root.path] + arguments
            let pipe = Pipe(); process.standardOutput = pipe; process.standardError = FileHandle.nullDevice
            try process.run()
            TestProcessRegistry.shared.register(process)
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            guard process.terminationStatus == 0 else { throw CocoaError(.fileReadUnknown) }
            return data
        }
        let revision = String(decoding: try git(["rev-parse", "HEAD"]), as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        let files = String(decoding: try git(["ls-files", "-z", "LLMini", "LLMiniTests", "LLMiniGitSandboxHelper", "Packages", "LLMini.xcodeproj", "project.yml"]), as: UTF8.self)
            .split(separator: "\0").map(String.init).sorted()
        var digest = SHA256()
        for path in files {
            digest.update(data: Data(path.utf8)); digest.update(data: Data([0]))
            digest.update(data: try Data(contentsOf: root.appendingPathComponent(path)))
            digest.update(data: Data([0]))
        }
        return Self(revision: revision, fingerprint: digest.finalize().map { String(format: "%02x", $0) }.joined())
    }
}
