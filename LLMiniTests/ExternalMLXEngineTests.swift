import Foundation
import Darwin
import CryptoKit
import AppKit
import XCTest
import MLXLMCommon
@testable import LLMini

private final class Recorder: @unchecked Sendable {
    private let lock = NSLock()
    private(set) var commands: [[String]] = []
    func append(_ arguments: [String]) { lock.lock(); commands.append(arguments); lock.unlock() }
    func reset() { lock.lock(); commands.removeAll(); lock.unlock() }
}

final class ExternalMLXEngineTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    @MainActor private final class MemoryWindow: NSWindow {
        var shown = true
        override var isVisible: Bool { shown }
        override var canBecomeMain: Bool { true }
    }

    @MainActor func testMemoryConfirmationCanUseVisibleAppWindowAfterLosingKeyStatus() {
        let window = MemoryWindow(contentRect: .zero, styleMask: [.titled], backing: .buffered, defer: true)
        window.isReleasedWhenClosed = false
        XCTAssertTrue(ModelMemoryConfirmation.presentationWindow(key: nil, main: window, windows: [window]) === window)
        XCTAssertTrue(ModelMemoryConfirmation.presentationWindow(key: nil, main: nil, windows: [window]) === window)
        let other = MemoryWindow(contentRect: .zero, styleMask: [.titled], backing: .buffered, defer: true)
        other.isReleasedWhenClosed = false
        XCTAssertNil(ModelMemoryConfirmation.presentationWindow(key: nil, main: nil, windows: [window, other]))
        XCTAssertTrue(ModelMemoryConfirmation.presentationWindow(key: other, main: window, windows: [window, other]) === other)
        window.shown = false
        XCTAssertNil(ModelMemoryConfirmation.presentationWindow(key: nil, main: window, windows: [window]))
    }
    private func makeRoot() throws -> URL {
        let root = TestFixtureDirectory.root.appendingPathComponent("MLXEngine-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        return root
    }

    private func installFakeInterpreter(in root: URL, script: String) throws -> URL {
        let bin = root.appendingPathComponent("bin")
        try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
        let interpreter = bin.appendingPathComponent("python3")
        try Data(script.utf8).write(to: interpreter)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: interpreter.path)
        return interpreter
    }

    private func adapterFixture(in root: URL, modelType: String = "test") throws -> ExternalModelAdapters.Package {
        let directory = root.appendingPathComponent("recipe")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let manifest = ExternalModelAdapters.Manifest(apiVersion: 1, id: "test-loader", version: "1.0",
            name: "Test loader", matches: ["model_type": modelType, "schema_version": "2", "components.text": "true"],
            dependencies: ["mlx": "0.32.0", "mlx-lm": "0.31.3"])
        try JSONEncoder().encode(manifest).write(to: directory.appendingPathComponent("manifest.json"))
        try Data("def load_text(path): raise RuntimeError('fixture')".utf8).write(to: directory.appendingPathComponent("adapter.py"))
        try Data("mlx==0.32.0 --hash=sha256:fixture".utf8).write(to: directory.appendingPathComponent("requirements.lock"))
        return try ExternalModelAdapters.read(directory)
    }

    func testAdapterMatchesEveryFormatConstraintWithoutExecutingCode() throws {
        let root = try makeRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let package = try adapterFixture(in: root)
        XCTAssertTrue(package.manifest.accepts(["model_type": "test", "schema_version": 2, "components": ["text": true]]))
        XCTAssertFalse(package.manifest.accepts(["model_type": "test", "schema_version": 1, "components": ["text": true]]))
        XCTAssertFalse(package.manifest.accepts(["model_type": "test", "schema_version": 2, "components": ["text": false]]))
        XCTAssertFalse(package.manifest.accepts(["model_type": "test"]))
    }

    func testBundledAdapterWheelIsContentBoundAndRejectsChangedOrEscapingFiles() throws {
        let root = try makeRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let original = try adapterFixture(in: root)
        let wheelName = "fixture_runtime-1.0-py3-none-any.whl"
        let bytes = Data("opaque wheel fixture".utf8)
        let digest = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
        let manifestFile = original.directory.appendingPathComponent("manifest.json")
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: manifestFile)) as? [String: Any])
        object["bundledWheels"] = [wheelName: digest]
        try JSONSerialization.data(withJSONObject: object).write(to: manifestFile)
        let wheelFile = original.directory.appendingPathComponent(wheelName)
        try bytes.write(to: wheelFile)
        let package = try ExternalModelAdapters.read(original.directory)
        XCTAssertNotEqual(package.digest, original.digest)
        try package.revalidate()
        try Data("changed".utf8).write(to: wheelFile)
        XCTAssertThrowsError(try package.revalidate())
        try bytes.write(to: wheelFile)
        try FileManager.default.removeItem(at: wheelFile)
        let retained = root.appendingPathComponent("retained.whl")
        try bytes.write(to: retained)
        try FileManager.default.createSymbolicLink(at: wheelFile, withDestinationURL: retained)
        XCTAssertThrowsError(try ExternalModelAdapters.read(original.directory))
        object["bundledWheels"] = ["../retained.whl": digest]
        try JSONSerialization.data(withJSONObject: object).write(to: manifestFile)
        XCTAssertThrowsError(try ExternalModelAdapters.read(original.directory))
    }

    func testBundledAdapterWheelInstallUsesCopiedDirectoryAndKeepsHashOnlyBinaryPolicy() async throws {
        let root = try makeRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let original = try adapterFixture(in: root)
        let wheelName = "fixture_runtime-1.0-py3-none-any.whl"
        let bytes = Data("opaque wheel fixture".utf8)
        let digest = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
        let manifestFile = original.directory.appendingPathComponent("manifest.json")
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: manifestFile)) as? [String: Any])
        object["bundledWheels"] = [wheelName: digest]
        try JSONSerialization.data(withJSONObject: object).write(to: manifestFile)
        try bytes.write(to: original.directory.appendingPathComponent(wheelName))
        let package = try ExternalModelAdapters.read(original.directory)
        let engine = ExternalMLXEngine.Layout(root: root.appendingPathComponent("engines/mlx"))
        let recorder = Recorder()
        let installed = try await ExternalModelAdapters.install(package, beside: engine,
            uv: URL(fileURLWithPath: "/fixture/uv"), run: { _, args, _ in
                recorder.append(args); return .success(Data())
            }, describe: { _ in
                .installed(.init(executable: "/fixture/python", python: "3.12", mlx: "0.32.0",
                    mlxLM: "0.31.3", architectures: ["test"]))
            })
        XCTAssertEqual(try Data(contentsOf: installed.directory.appendingPathComponent(wheelName)), bytes)
        XCTAssertEqual(installed.digest, package.digest)
        XCTAssertEqual(recorder.commands.count, 2)
        XCTAssertEqual(Array(recorder.commands[1].prefix(4)), ["--directory", installed.directory.path, "pip", "sync"])
        XCTAssertTrue(recorder.commands[1].contains("--require-hashes"))
        XCTAssertTrue(recorder.commands[1].contains("--only-binary"))
        XCTAssertTrue(recorder.commands[1].contains(":all:"))
    }

    func testAdapterInspectionAndSelectionRejectOversizeAndSymlinkMetadata() throws {
        let root = try makeRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let package = try adapterFixture(in: root)
        let source = package.directory.appendingPathComponent("adapter.py")
        let kept = package.directory.appendingPathComponent("original.py")
        try FileManager.default.moveItem(at: source, to: kept)
        try FileManager.default.createSymbolicLink(at: source, withDestinationURL: kept)
        XCTAssertThrowsError(try ExternalModelAdapters.read(package.directory))
        try FileManager.default.removeItem(at: source)
        XCTAssertTrue(FileManager.default.createFile(atPath: source.path, contents: Data()))
        let handle = try FileHandle(forWritingTo: source)
        try handle.truncate(atOffset: UInt64(ExternalModelAdapters.maximumFileBytes + 1))
        try handle.close()
        XCTAssertThrowsError(try ExternalModelAdapters.read(package.directory))
        let active = root.appendingPathComponent("active.json")
        let selection = Data(#"{"current":"1.0","previous":null}"#.utf8)
        try selection.write(to: active)
        XCTAssertEqual(try ExternalModelAdapters.selection(in: root).current, "1.0")
        try FileManager.default.removeItem(at: active)
        let target = root.appendingPathComponent("selection.json")
        try selection.write(to: target)
        try FileManager.default.createSymbolicLink(at: active, withDestinationURL: target)
        XCTAssertThrowsError(try ExternalModelAdapters.selection(in: root))
    }

    func testNativeBonsaiCanBindItsMatchingAdapterOnlyAsAnExplicitFallback() throws {
        let root = try makeRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let adapter = try adapterFixture(in: root, modelType: BonsaiNativeLoader.modelType)
        let package = root.appendingPathComponent("model")
        try FileManager.default.createDirectory(at: package, withIntermediateDirectories: true)
        try Data(#"{"model_type":"prism_hadamard_qwen35","schema_version":2,"components":{"text":true},"requires_runtime":"runtime.py"}"#.utf8)
            .write(to: package.appendingPathComponent("config.json"))
        try Data("weights".utf8).write(to: package.appendingPathComponent("model.safetensors"))
        var model = DiscoveredModel(inspection: .init(canonicalURL: package, format: .mlxSafetensors,
            architecture: BonsaiNativeLoader.modelType, kind: .llm, capabilities: .init(contextWindow: 8192),
            weightLayout: .single("model.safetensors"), sizeBytes: 7, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 2, isModelPackage: true))
        var description = ExternalMLXEngine.Description(executable: "/fixture/python", python: "3.12",
            mlx: "0.32.0", mlxLM: "0.31.3", architectures: [BonsaiNativeLoader.modelType])
        description.adapterDigest = adapter.digest
        model.externalFallback = try XCTUnwrap(ExternalMLXEngine.chatBinding(for: model,
            layout: adapter.layout, description: description))
        XCTAssertNil(model.externalEngine)
        XCTAssertTrue(model.canLoadInChat)
        XCTAssertFalse(try model.selectingExternalFallback().canLoadInChat)
        XCTAssertNil(ExternalMLXEngine.chatBinding(for: model, layout: .init(root: root), description: description),
            "A native package must not silently enter the generic Python loader")
    }

    func testAdapterUpdateRequiresSameIdentityAndStrictlyNewerNumericVersion() throws {
        let root = try makeRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let installed = try adapterFixture(in: root)
        let candidateManifest = ExternalModelAdapters.Manifest(apiVersion: 2, id: installed.manifest.id,
            version: "1.1.0", name: "Updated loader", matches: installed.manifest.matches,
            dependencies: installed.manifest.dependencies,
            agent: .init(dialect: .qwenXML, templateSHA256: String(repeating: "a", count: 64)))
        let candidate = ExternalModelAdapters.Package(directory: installed.directory, manifest: candidateManifest, digest: "new")
        XCTAssertEqual(ExternalModelAdapters.update(for: installed, candidates: [candidate]), candidate)
        XCTAssertNil(ExternalModelAdapters.update(for: candidate, candidates: [installed]))
        XCTAssertNil(ExternalModelAdapters.update(for: installed, candidates: [installed]))
        XCTAssertTrue(ExternalModelAdapters.isNewer("1.10.0", than: "1.9.0"))
        XCTAssertFalse(ExternalModelAdapters.isNewer("1.0.0", than: "1.0"))
        XCTAssertFalse(ExternalModelAdapters.isNewer("latest", than: "1.0"))
        XCTAssertFalse(ExternalModelAdapters.isNewer("1.1-beta", than: "1.0"))
    }

    func testDedicatedRuntimeBindsOnlyToMatchingAdapterAndRevokesChangedConsent() throws {
        let root = try makeRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let adapter = try adapterFixture(in: root)
        let package = root.appendingPathComponent("model")
        try FileManager.default.createDirectory(at: package, withIntermediateDirectories: true)
        try Data(#"{"model_type":"test","schema_version":2,"components":{"text":true},"requires_runtime":"runtime.py"}"#.utf8)
            .write(to: package.appendingPathComponent("config.json"))
        try Data("weights".utf8).write(to: package.appendingPathComponent("model.safetensors"))
        let inspection = ModelPackageInspection(canonicalURL: package, format: .mlxSafetensors,
            architecture: "test", kind: .llm, capabilities: .init(contextWindow: 8192),
            weightLayout: .single("model.safetensors"), sizeBytes: 7,
            incompatibilities: [.requiresDedicatedRuntime("runtime.py")], preOpensThinking: false,
            directEntryCount: 2, isModelPackage: true)
        let model = DiscoveredModel(inspection: inspection)
        var description = ExternalMLXEngine.Description(executable: "/fixture/python", python: "3.12",
            mlx: "0.32.0", mlxLM: "0.31.3", architectures: ["test"])
        description.adapterDigest = adapter.digest
        let binding = try XCTUnwrap(ExternalMLXEngine.chatBinding(for: model, layout: adapter.layout, description: description))
        XCTAssertFalse(binding.isAuthorized)
        XCTAssertNil(ExternalMLXEngine.chatBinding(for: model, layout: .init(root: root), description: description))
        try Data("def load_text(path): return None".utf8).write(to: adapter.directory.appendingPathComponent("adapter.py"))
        XCTAssertNil(ExternalMLXEngine.chatBinding(for: model, layout: adapter.layout, description: description))
        let changed = try ExternalModelAdapters.read(adapter.directory)
        description.adapterDigest = changed.digest
        let updated = try XCTUnwrap(ExternalMLXEngine.chatBinding(for: model, layout: changed.layout, description: description))
        XCTAssertNotEqual(binding.consentKey, updated.consentKey)
        XCTAssertFalse(updated.isAuthorized)
    }

    func testAdapterChangesAndSymlinkedCodeAreRejected() throws {
        let root = try makeRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let package = try adapterFixture(in: root)
        let code = package.directory.appendingPathComponent("adapter.py")
        try Data("changed".utf8).write(to: code)
        XCTAssertThrowsError(try package.revalidate())
        try FileManager.default.removeItem(at: code)
        try FileManager.default.createSymbolicLink(at: code, withDestinationURL: package.directory.appendingPathComponent("manifest.json"))
        XCTAssertThrowsError(try ExternalModelAdapters.read(package.directory))
    }

    func testAdapterInterfaceAndPathTraversalAreRejected() throws {
        let root = try makeRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let package = try adapterFixture(in: root)
        let file = package.directory.appendingPathComponent("manifest.json")
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any])
        object["apiVersion"] = 3
        try JSONSerialization.data(withJSONObject: object).write(to: file)
        XCTAssertNoThrow(try ExternalModelAdapters.read(package.directory))
        object["apiVersion"] = 4
        try JSONSerialization.data(withJSONObject: object).write(to: file)
        XCTAssertThrowsError(try ExternalModelAdapters.read(package.directory))
        object["apiVersion"] = 1; object["id"] = "../mlx"
        try JSONSerialization.data(withJSONObject: object).write(to: file)
        XCTAssertThrowsError(try ExternalModelAdapters.read(package.directory))
        let active = root.appendingPathComponent("active.json")
        try JSONEncoder().encode(ExternalModelAdapters.Selection(current: "../mlx", previous: nil)).write(to: active)
        XCTAssertThrowsError(try ExternalModelAdapters.selection(in: root))
    }

    func testFailedAdapterInstallDoesNotChangeActiveVersionOrExistingEngine() async throws {
        let root = try makeRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let package = try adapterFixture(in: root)
        let engine = ExternalMLXEngine.Layout(root: root.appendingPathComponent("engines/mlx"))
        let directory = ExternalModelAdapters.root(beside: engine).appendingPathComponent(package.manifest.id)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let active = directory.appendingPathComponent("active.json")
        let before = try JSONEncoder().encode(ExternalModelAdapters.Selection(current: "retained", previous: nil))
        try before.write(to: active)
        let recorder = Recorder()
        do {
            _ = try await ExternalModelAdapters.install(package, beside: engine, uv: URL(fileURLWithPath: "/fixture/uv"), run: { _, args, _ in
                recorder.append(args)
                return args.first == "venv" ? .success(Data()) : .failure(.launchFailed("simulated install failure"))
            })
            XCTFail("installation must fail")
        } catch { XCTAssertTrue(error.localizedDescription.contains("simulated install failure")) }
        XCTAssertEqual(try Data(contentsOf: active), before)
        XCTAssertFalse(FileManager.default.fileExists(atPath: engine.root.path))
        let abandoned = (try? FileManager.default.contentsOfDirectory(atPath: directory.appendingPathComponent("versions").path)) ?? []
        XCTAssertTrue(abandoned.isEmpty, "A failed install must release its newly owned version tree")
        XCTAssertEqual(recorder.commands.count, 2)
        XCTAssertTrue(recorder.commands[1].contains("--require-hashes"))
        XCTAssertTrue(recorder.commands[1].contains("--only-binary"))
    }

    func testBundledBonsaiRecipeRequiresSchemaTwoAndGroupedVLMWeights() throws {
        let package = try ExternalModelAdapters.bundledPrism()
        XCTAssertEqual(package.manifest.matches["schema_version"], "2")
        XCTAssertEqual(package.manifest.matches["tensor_namespace"], "mlx-vlm-qwen3_5")
        XCTAssertEqual(package.manifest.matches["gdn_activation_layout"], "grouped")
        XCTAssertEqual(package.manifest.dependencies["mlx-vlm"], "0.6.3")
        XCTAssertEqual(package.manifest.apiVersion, 3)
        XCTAssertEqual(package.manifest.agent?.dialect, .tokenizer)
        XCTAssertEqual(package.manifest.agent?.defaultThinkingOff, true)
        XCTAssertNoThrow(try package.revalidate())
    }

    func testMissingEngineIsNotAnError() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let status = await ExternalMLXEngine.status(of: .init(root: root))
        XCTAssertEqual(status, .notInstalled)
    }

    /// A `uv` environment links `bin/python3` to the interpreter it manages, so
    /// a link leaving the engine directory is the normal case and must work.
    func testLinkedInterpreterIsAcceptedAndDirectoriesAreNot() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = root.deletingLastPathComponent()
            .appendingPathComponent("MLXEngineStore-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: store, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: store) }
        let base = store.appendingPathComponent("python3.12")
        try Data("#!/bin/sh\nexit 0\n".utf8).write(to: base)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: base.path)

        let bin = root.appendingPathComponent("bin")
        try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
        let interpreter = bin.appendingPathComponent("python3")
        try FileManager.default.createSymbolicLink(atPath: interpreter.path, withDestinationPath: base.path)

        let layout = ExternalMLXEngine.Layout(root: root)
        XCTAssertEqual(layout.validatedInterpreter()?.path, base.resolvingSymlinksInPath().path)

        // A directory in that place is never launched.
        try FileManager.default.removeItem(at: interpreter)
        try FileManager.default.createDirectory(at: interpreter, withIntermediateDirectories: false)
        XCTAssertNil(layout.validatedInterpreter())
    }

    func testNonExecutableInterpreterIsNotInstalled() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let bin = root.appendingPathComponent("bin")
        try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
        try Data("not executable".utf8).write(to: bin.appendingPathComponent("python3"))
        let status = await ExternalMLXEngine.status(of: .init(root: root))
        XCTAssertEqual(status, .notInstalled)
    }

    func testDescriptionIsReadFromTheEngineItself() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        _ = try installFakeInterpreter(in: root, script: """
            #!/bin/sh
            printf '%s' '{"executable":"/engine/bin/python3","python":"3.12.13","mlx":"0.32.2","mlx_lm":"0.31.3","architectures":["qwen3_5","kimi_k25","glm_moe_dsa"]}'
            """)

        let status = await ExternalMLXEngine.status(of: .init(root: root))
        guard case .installed(let description) = status else {
            return XCTFail("Expected an installed engine, got \(status)")
        }
        XCTAssertEqual(description.mlxLM, "0.31.3")
        XCTAssertEqual(description.python, "3.12.13")
        XCTAssertTrue(description.builds("kimi_k25"))
        XCTAssertFalse(description.builds("prism_hadamard_qwen35"))
    }

    func testMalformedDescriptionIsReportedRatherThanTrusted() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        _ = try installFakeInterpreter(in: root, script: "#!/bin/sh\nprintf 'not json'\n")
        let status = await ExternalMLXEngine.status(of: .init(root: root))
        guard case .unusable = status else {
            return XCTFail("Expected an unusable engine, got \(status)")
        }
    }

    func testFailedEngineReportsItsOwnLastErrorLine() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        _ = try installFakeInterpreter(in: root, script: """
            #!/bin/sh
            echo "Traceback (most recent call last):" >&2
            echo "ModuleNotFoundError: No module named 'mlx_lm'" >&2
            exit 1
            """)
        let status = await ExternalMLXEngine.status(of: .init(root: root))
        XCTAssertEqual(status, .unusable("ModuleNotFoundError: No module named 'mlx_lm'"))
    }

    /// A package that ships its own model code makes `transformers` ask on stdin
    /// whether to run it. The engine must never inherit a terminal for that.
    func testEngineCannotReadStandardInput() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        _ = try installFakeInterpreter(in: root, script: """
            #!/bin/sh
            if read -r answer; then echo "read:$answer" >&2; exit 1; fi
            printf '%s' '{"executable":"/engine/bin/python3","python":"3.12.13","mlx":"0.32.2","mlx_lm":"0.31.3","architectures":[]}'
            """)
        let status = await ExternalMLXEngine.status(of: .init(root: root))
        guard case .installed = status else {
            return XCTFail("stdin must be closed, got \(status)")
        }
    }

    func testProbeStopsAnEngineThatNeverAnswers() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let interpreter = try installFakeInterpreter(in: root, script: "#!/bin/sh\nsleep 120\n")
        let started = Date()
        let result = await ExternalMLXEngine.runProcess(interpreter, [], timeout: 2)
        XCTAssertLessThan(Date().timeIntervalSince(started), 20, "The deadline must bound the probe")
        XCTAssertEqual(result, .failure(.timedOut))
    }

    func testInstallationCommandsNameTheEngineAndNeverTheSystemPython() {
        let layout = ExternalMLXEngine.Layout(root: URL(fileURLWithPath: "/tmp/engine"))
        let uv = URL(fileURLWithPath: "/opt/uv")
        let environment = ExternalMLXEngine.environmentCommand(for: layout, uv: uv)
        XCTAssertEqual(environment, ["/opt/uv", "venv", "--python", "3.12", "/tmp/engine"])
        let install = ExternalMLXEngine.installationCommand(for: layout, uv: uv)
        XCTAssertEqual(Array(install[0..<5]),
                       ["/opt/uv", "pip", "install", "--python", "/tmp/engine/bin/python3"])
        XCTAssertTrue(install.contains("mlx-lm==0.32.2"))
        XCTAssertTrue(install.contains("mlx==0.32.4"))
        // The heavy training and evaluation extras are deliberately absent.
        XCTAssertFalse(install.contains("datasets"))
        XCTAssertFalse(install.contains("lm-eval"))
    }

    func testDefaultLayoutStaysInsideApplicationSupport() throws {
        let layout = try XCTUnwrap(ExternalMLXEngine.Layout.applicationSupport())
        XCTAssertTrue(layout.root.path.hasSuffix("/\(LocalChatStore.directoryName)/engines/mlx"), layout.root.path)
        XCTAssertEqual(layout.interpreter.lastPathComponent, "python3")
    }

    // MARK: - What the engine can actually be asked

    func testLoaderKindDecidesWhetherTheEngineCanBeAsked() {
        // mlx-lm imports `model_file` and ignores any other key, so a pack that
        // names its loader differently cannot run here whatever the owner answers.
        XCTAssertEqual(ExternalModelLoaderDeclaration.read(config: ["model_type": "k2", "model_file": "k2.py"]),
                       .modelFile("k2.py"))
        XCTAssertEqual(ExternalModelLoaderDeclaration.read(
                           config: ["model_type": "prism", "requires_runtime": "runtime/artifact.py"]),
                       .unsupportedKey("requires_runtime", file: "runtime/artifact.py"))
        XCTAssertEqual(ExternalModelLoaderDeclaration.read(config: ["model_type": "qwen3_5"]), .none)
        XCTAssertEqual(ExternalModelLoaderDeclaration.read(config: [:]), .none)
    }

    // MARK: - Installation

    func testInstallationReportsAMissingUV() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let outcome = await ExternalMLXEngine.install(
            into: .init(root: root.appendingPathComponent("engine")),
            uv: nil,
            locate: { _ in nil },
            run: { _, _, _ in .success(Data()) },
            describe: { _ in .notInstalled })
        XCTAssertEqual(outcome, .missingUV)
    }

    func testInstallationCreatesTheEnvironmentOnlyWhenItIsMissing() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = root.appendingPathComponent("engine")
        let recorded = Recorder()
        let description = ExternalMLXEngine.Description(
            executable: "/engine/bin/python3", python: "3.12.13", mlx: "0.32.2",
            mlxLM: "0.31.3", architectures: ["qwen3_5"])

        var outcome = await ExternalMLXEngine.install(
            into: .init(root: engine), uv: URL(fileURLWithPath: "/opt/uv"),
            run: { _, arguments, _ in recorded.append(arguments); return .success(Data()) },
            describe: { _ in .installed(description) })
        XCTAssertEqual(outcome, .installed(description))
        XCTAssertEqual(recorded.commands.first?.first, "venv", "a missing engine is created first")
        XCTAssertEqual(recorded.commands.last?.first, "pip")

        // Explicit update upgrades an existing environment without recreating it.
        try FileManager.default.createDirectory(at: engine.appendingPathComponent("bin"),
                                                withIntermediateDirectories: true)
        let interpreter = engine.appendingPathComponent("bin/python3")
        try Data("#!/bin/sh\nexit 0\n".utf8).write(to: interpreter)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: interpreter.path)
        recorded.reset()
        outcome = await ExternalMLXEngine.install(
            into: .init(root: engine), uv: URL(fileURLWithPath: "/opt/uv"),
            run: { _, arguments, _ in recorded.append(arguments); return .success(Data()) },
            describe: { _ in .installed(description) })
        XCTAssertEqual(outcome, .installed(description))
        XCTAssertEqual(recorded.commands.count, 1)
        XCTAssertEqual(recorded.commands.first?.first, "pip")
        XCTAssertTrue(recorded.commands.first?.contains("mlx==0.32.4") == true)
    }

    func testInstallationCarriesTheEnginesOwnFailureText() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let outcome = await ExternalMLXEngine.install(
            into: .init(root: root.appendingPathComponent("engine")),
            uv: URL(fileURLWithPath: "/opt/uv"),
            run: { _, _, _ in .failure(.launchFailed("No solution found when resolving dependencies")) },
            describe: { _ in .notInstalled })
        XCTAssertEqual(outcome, .failed("No solution found when resolving dependencies"))
    }

    func testVersionedEngineInstallPreservesOldEnvironmentAndRollsBack() async throws {
        let root = try makeRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let base = ExternalMLXEngine.Layout(root: root.appendingPathComponent("mlx"))
        try FileManager.default.createDirectory(at: base.root, withIntermediateDirectories: true)
        let marker = base.root.appendingPathComponent("owner.txt")
        try Data("preserve".utf8).write(to: marker)
        let details = ExternalMLXEngine.Description(executable: "/fixture/python", python: "3.12", mlx: "new", mlxLM: "new",
            architectures: ["new"], environmentFingerprint: String(repeating: "a", count: 64))
        let outcome = await ExternalEngineVersions.install(beside: base) { candidate in
            XCTAssertNotEqual(candidate.root, base.root)
            XCTAssertEqual(candidate.root.deletingLastPathComponent(), ExternalEngineVersions.catalog(for: base))
            XCTAssertTrue(ExternalMLXEngine.environmentCommand(for: candidate, uv: URL(fileURLWithPath: "/fixture/uv")).contains("--allow-existing"))
            return .installed(details)
        }
        XCTAssertEqual(outcome, .installed(details))
        let selected = try ExternalEngineVersions.selected(beside: base)
        XCTAssertNotEqual(selected.root, base.root)
        let binding = ExternalMLXEngine.ChatBinding(layout: selected, description: details, packageFingerprint: "package", customCodeFile: nil)
        XCTAssertNoThrow(try binding.validateSelection())
        try await ExternalEngineVersions.rollback(beside: base, describe: { _ in .installed(details) })
        XCTAssertEqual(try ExternalEngineVersions.selected(beside: base).root, base.root)
        XCTAssertThrowsError(try binding.validateSelection())
        XCTAssertEqual(try Data(contentsOf: marker), Data("preserve".utf8))
        XCTAssertTrue(FileManager.default.fileExists(atPath: selected.root.path))
        XCTAssertFalse(ExternalMLXEngine.environmentCommand(for: selected, uv: URL(fileURLWithPath: "/fixture/uv")).contains("--allow-existing"))
    }

    func testFailedVersionedEngineInstallAndInvalidPointerNeverSelectAnotherEnvironment() async throws {
        let root = try makeRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let base = ExternalMLXEngine.Layout(root: root.appendingPathComponent("mlx"))
        let result = await ExternalEngineVersions.install(beside: base, install: { _ in .failed("network unavailable") })
        XCTAssertEqual(result, .failed("network unavailable"))
        let abandoned = try FileManager.default.contentsOfDirectory(atPath: ExternalEngineVersions.catalog(for: base).path)
        XCTAssertTrue(abandoned.isEmpty, "A failed install must release its newly owned environment")
        XCTAssertEqual(try ExternalEngineVersions.selected(beside: base).root, base.root)
        let file = ExternalEngineVersions.selectionURL(for: base)
        try Data(#"{"current":"../escape","canRollback":false}"#.utf8).write(to: file)
        XCTAssertThrowsError(try ExternalEngineVersions.selected(beside: base))
    }

    func testVersionedInstallRecoversOnlyMarkedDeadUnselectedEnvironments() async throws {
        let root = try makeRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let base = ExternalMLXEngine.Layout(root: root.appendingPathComponent("mlx"))
        try FileManager.default.createDirectory(at: ExternalEngineVersions.catalog(for: base), withIntermediateDirectories: true)
        let parent = try AppUpdateDirectory(ExternalEngineVersions.catalog(for: base))
        let dead = AppUpdateProcessIdentity(pid: Int32.max, seconds: 0, microseconds: 0)
        var abandoned: AppOwnedInstallationDirectory? = try .init(parent: parent, name: UUID().uuidString, kind: "engine", owner: dead)
        let abandonedURL = try XCTUnwrap(abandoned).directory.url
        try XCTUnwrap(abandoned).directory.write(Data(repeating: 7, count: 16_384), name: "partial.bin")
        abandoned = nil // Simulate a crashed preparation releasing its lock.
        var retained: AppOwnedInstallationDirectory? = try .init(parent: parent, name: UUID().uuidString, kind: "engine", owner: dead)
        let selected = try XCTUnwrap(retained).directory.url.lastPathComponent
        retained = nil
        try JSONEncoder().encode(ExternalEngineVersions.Selection(current: selected, previous: nil, canRollback: true))
            .write(to: ExternalEngineVersions.selectionURL(for: base))
        let live = try AppOwnedInstallationDirectory(parent: parent, name: UUID().uuidString, kind: "engine")
        let unknown = try parent.createDirectory(UUID().uuidString)
        try unknown.write(Data("preserve".utf8), name: "owner.txt")
        let result = await ExternalEngineVersions.install(beside: base) { _ in .failed("fixture") }
        XCTAssertEqual(result, .failed("fixture"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: abandonedURL.path), "Interrupted bytes must be reclaimed")
        XCTAssertEqual(try parent.children(maximum: 10), [selected, live.directory.url.lastPathComponent, unknown.url.lastPathComponent].sorted())
        XCTAssertEqual(try ExternalEngineVersions.selection(for: base).current, selected)
        try live.discard()
    }

    func testCancelledAdapterInstallRemovesPartialBytesAfterInstallerReturns() async throws {
        let root = try makeRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let package = try adapterFixture(in: root)
        let engine = ExternalMLXEngine.Layout(root: root.appendingPathComponent("engines/mlx"))
        let task = Task {
            try await ExternalModelAdapters.install(package, beside: engine, uv: URL(fileURLWithPath: "/fixture/uv"), run: { _, arguments, _ in
                guard let path = arguments.last else { return .failure(.launchFailed("Missing fixture environment")) }
                let environment = URL(fileURLWithPath: path)
                try? FileManager.default.createDirectory(at: environment, withIntermediateDirectories: true)
                try? Data(repeating: 42, count: 16_384).write(to: environment.appendingPathComponent("partial.bin"))
                withUnsafeCurrentTask { $0?.cancel() }
                return .success(Data())
            })
        }
        do { _ = try await task.value; XCTFail("Cancelled install selected a version") }
        catch is CancellationError {} catch { XCTFail("Unexpected error: \(error)") }
        let versions = ExternalModelAdapters.root(beside: engine).appendingPathComponent(package.manifest.id + "/versions")
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: versions.path), [])
        XCTAssertTrue(ExternalModelAdapters.installed(beside: engine).isEmpty)
    }

    // MARK: - Session protocol

    /// A stand-in worker that speaks the same protocol without loading anything,
    /// so the client is tested without a model or an engine.
    /// The stand-in speaks the protocol in Python rather than shell: a shell
    /// block-buffers into a pipe and its replies would never arrive, which is
    /// exactly why the real worker flushes after every message.
    private func installScriptedWorker(in root: URL, sendsPromptProgress: Bool = false) throws {
        _ = try installFakeInterpreter(in: root, script: """
            #!/bin/sh
            export LLMINI_TEST_PROGRESS_GATE="$0.progress-ready"
            exec /usr/bin/python3 -c "
            import json, os, sys, time
            n = 0
            def say(message):
                sys.stdout.write(json.dumps(message) + chr(10))
                sys.stdout.flush()
            say({'event': 'ready'})
            for line in sys.stdin:
                request = json.loads(line)
                n += 1
                operation = request.get('op')
                if operation == 'load':
                    if 'refuse' in request.get('path', ''):
                        say({'id': n, 'ok': False, 'error': 'custom_code_not_confirmed', 'detail': 'model.py'})
                    else:
                        say({'id': n, 'ok': True, 'seconds': 1.5, 'architecture': 'qwen3_5', 'custom_code': True})
                elif operation == 'generate':
                    if \(sendsPromptProgress ? "True" : "False") and request.get('prompt_progress'):
                        say({'id': n, 'event': 'prompt_progress', 'processed_tokens': 50, 'prompt_tokens': 100})
                        while not os.path.exists(os.environ['LLMINI_TEST_PROGRESS_GATE']):
                            time.sleep(0.01)
                    say({'id': n, 'event': 'token', 'text': 'one '})
                    say({'id': n, 'event': 'token', 'text': 'two'})
                    say({'id': n, 'ok': True, 'event': 'done', 'tokens': 2, 'seconds': 0.25, 'stopped': False})
                elif operation == 'unload':
                    say({'id': n, 'ok': True})
                elif operation == 'shutdown':
                    say({'id': n, 'ok': True, 'event': 'shutdown'})
                    break
                else:
                    say({'id': n, 'ok': False, 'error': 'unknown_op'})
            "
            """)
    }

    func testSessionLoadsGeneratesAndShutsDown() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try installScriptedWorker(in: root)
        let session = try ExternalMLXEngine.Session.start(in: .init(root: root))
        let loaded = try await session.load(package: URL(fileURLWithPath: "/models/fixture"),
                                            allowCustomCode: true)
        XCTAssertEqual(loaded.architecture, "qwen3_5")
        XCTAssertTrue(loaded.executedCustomCode)

        var text = ""
        var finish: ExternalMLXEngine.Event?
        for await event in await session.generate(
            messages: [["role": "user", "content": "hello"]], maximumTokens: 8
        ) {
            switch event {
            case .token(let chunk): text += chunk
            case .finished: finish = event
            }
        }
        XCTAssertEqual(text, "one two")
        XCTAssertEqual(finish, .finished(tokens: 2, seconds: 0.25, stopped: false))

        try await session.unload()
        await session.shutdown()
        let running = await session.isRunning
        XCTAssertFalse(running)
    }

    func testPromptProgressMessageDecodesMeasuredTokenCounts() throws {
        let message = try JSONDecoder().decode(ExternalMLXEngine.WorkerMessage.self,
            from: Data(#"{"id":7,"event":"prompt_progress","processed_tokens":42,"prompt_tokens":100}"#.utf8))
        let progress = try XCTUnwrap(message.promptProgress(within: 8192))
        XCTAssertEqual(message.id, 7)
        XCTAssertEqual(progress.processed, 42)
        XCTAssertEqual(progress.total, 100)

        let old = try JSONDecoder().decode(ExternalMLXEngine.WorkerMessage.self,
            from: Data(#"{"id":7,"event":"done","ok":true,"prompt_tokens":100}"#.utf8))
        XCTAssertNil(old.processedTokens)
        XCTAssertNil(old.promptProgress(within: 8192))
    }

    func testPromptProgressRejectsMissingAndOutOfBoundsCounts() throws {
        for fields in [#""prompt_tokens":100"#,
                       #""processed_tokens":-1,"prompt_tokens":100"#,
                       #""processed_tokens":1,"prompt_tokens":0"#,
                       #""processed_tokens":101,"prompt_tokens":100"#,
                       #""processed_tokens":1,"prompt_tokens":8193"#] {
            let data = Data((#"{"event":"prompt_progress","# + fields + "}").utf8)
            let message = try JSONDecoder().decode(ExternalMLXEngine.WorkerMessage.self, from: data)
            XCTAssertNil(message.promptProgress(within: 8192), fields)
        }
        XCTAssertThrowsError(try JSONDecoder().decode(ExternalMLXEngine.WorkerMessage.self,
            from: Data(#"{"event":"prompt_progress","processed_tokens":"42","prompt_tokens":100}"#.utf8)))
    }

    func testSessionAcceptsOptionalProgressAndAnOldWorkerWithoutIt() async throws {
        for sendsProgress in [true, false] {
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            try installScriptedWorker(in: root, sendsPromptProgress: sendsProgress)
            let session = try ExternalMLXEngine.Session.start(in: .init(root: root))
            let progress = PromptProcessingProgress()
            let stream = try await session.chatStream(messages: [["role": "user", "content": "hello"]],
                parameters: .init(), template: [:], contextLimit: 8192, promptProgress: progress)
            if sendsProgress {
                let deadline = ContinuousClock.now.advanced(by: .seconds(2))
                while progress.percentage == nil, ContinuousClock.now < deadline {
                    try await Task.sleep(for: .milliseconds(10))
                }
                XCTAssertEqual(progress.percentage, 50)
                try Data().write(to: root.appendingPathComponent("bin/python3.progress-ready"))
            }
            var text = ""
            for try await event in stream {
                if case .chunk(let chunk) = event { text += chunk }
            }
            XCTAssertEqual(text, "one two")
            XCTAssertNil(progress.percentage)
            await session.shutdown()
        }
    }

    func testSessionReportsAPackageThatNeedsOwnerConfirmation() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try installScriptedWorker(in: root)
        let session = try ExternalMLXEngine.Session.start(in: .init(root: root))
        do {
            _ = try await session.load(package: URL(fileURLWithPath: "/refuse/custom"))
            XCTFail("A package with its own model code must not load unconfirmed")
        } catch ExternalMLXEngine.SessionError.customCodeNotConfirmed(let file) {
            XCTAssertEqual(file, "model.py")
        }
        await session.shutdown()
    }

    func testSessionRefusesToStartWithoutAnEngine() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        XCTAssertThrowsError(try ExternalMLXEngine.Session.start(in: .init(root: root))) { error in
            XCTAssertEqual(error as? ExternalMLXEngine.SessionError, .notInstalled)
        }
    }

    /// The worker deliberately sends well-formed codec responses that violate
    /// selection. This exercises the Swift transport boundary independently of
    /// the Python worker's own checks, without loading a model or running tools.
    private func bufferedAPI3Session(in root: URL, protocolTrace: RawProtocolTrace = .shared,
                                        phaseGate: URL? = nil) throws -> ExternalMLXEngine.Session {
        let original = try adapterFixture(in: root)
        let manifest = ExternalModelAdapters.Manifest(apiVersion: 3, id: original.manifest.id,
            version: "3.0", name: "Buffered API3 transport fixture", matches: original.manifest.matches,
            dependencies: original.manifest.dependencies,
            agent: .init(dialect: .defaultJSON, templateSHA256: String(repeating: "a", count: 64)))
        try JSONEncoder().encode(manifest).write(to: original.directory.appendingPathComponent("manifest.json"))
        let adapter = try ExternalModelAdapters.read(original.directory)
        _ = try installFakeInterpreter(in: adapter.layout.root, script: """
            #!/usr/bin/python3
            import base64, hashlib, json, os, select, sys, time
            gate = base64.b64decode('\(Data((phaseGate?.path ?? "").utf8).base64EncodedString())').decode()
            def say(value): print(json.dumps(value), flush=True)
            def wait_gate(suffix, request):
                deadline = time.monotonic() + 10
                while not os.path.exists(gate + suffix):
                    if time.monotonic() > deadline: raise RuntimeError('test_gate_timeout')
                    if select.select([sys.stdin], [], [], 0.01)[0]:
                        control = json.loads(sys.stdin.readline())
                        if control['op'] in ('stop', 'shutdown'):
                            # A late valid transport token must not revive Stop.
                            say({'id': request['id'], 'event': 'token', 'sequence': 1, 'text': 'late',
                                 'decoded_token': '</think>', 'counts_as_token': True, 'token_seconds': 0.2})
                            say({'id': request['id'], 'ok': True, 'event': 'done', 'stopped': True,
                                 'tokens': 2, 'generate_seconds': 0.3})
                            return False
                return True
            for line in sys.stdin:
                request = json.loads(line)
                op = request['op']
                if op == 'shutdown': break
                reply = {'id': request.get('id'), 'ok': True}
                if op == 'generate':
                    scenario = request['prompt']['messages'][-1]['content']
                    functions = [{'name': 'read_file', 'arguments': {'path': 'source.txt'}}]
                    choice = 'read_file'
                    raw = 'answer' if not functions else json.dumps(functions, sort_keys=True)
                    codec, finish = 'default-json-v1', 'stop'
                    if gate:
                        say({'id': request['id'], 'event': 'prepared_metrics',
                             'prompt_tokens': 1000, 'reused_tokens': 900, 'cache_break_at_token': 42})
                        # Wrong-generation data cannot end this pass's prefill or
                        # mark it decoding. The subsequent 50% is an ordered fence.
                        say({'id': request['id'] - 1, 'event': 'token', 'sequence': 0, 'text': raw})
                        say({'id': request['id'], 'event': 'prompt_progress',
                             'processed_tokens': 50, 'prompt_tokens': 100})
                        if not wait_gate('.tokens', request): continue
                    say({'id': request['id'], 'event': 'token',
                         'sequence': 2 if scenario == 'phase-invalid' else 0, 'text': raw,
                         'decoded_token': '<think>', 'counts_as_token': True, 'token_seconds': 0.1})
                    if gate:
                        say({'id': request['id'], 'event': 'token', 'sequence': 0, 'text': raw})
                        if not wait_gate('.done', request): continue
                    reply.update(event='done', sequence=1, finish_reason=finish, tokens=1,
                                 prompt_tokens=1000, reused_tokens=900, codec_response={
                        'version': 3, 'codec': codec,
                        'rawSHA256': hashlib.sha256(raw.encode()).hexdigest(),
                        'functions': functions, 'visible': raw if not functions else ''})
                elif op == 'load': reply.update(architecture='test', seconds=0.01, custom_code=True)
                print(json.dumps(reply), flush=True)
            """)
        return try ExternalMLXEngine.Session.start(in: adapter.layout, protocolTrace: protocolTrace)
    }

    private var bufferedAPI3Tools: [ToolSpec] {
        AgentToolbox.toolSpecs.filter {
            ["read_file", "write_file"].contains(($0["function"] as? [String: any Sendable])?["name"] as? String ?? "")
        }
    }

    @MainActor
    func testBufferedAPI3ReportsGenerationBeforeDoneWithoutReleasingOutput() async throws {
        for ending in ["done", "stop", "phase-invalid"] {
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            let gate = root.appendingPathComponent("generation-gate")
            let session = try bufferedAPI3Session(in: root, phaseGate: gate)
            do {
                let prompt = try ExternalAgentProtocol.Prompt(messages: [.user(ending)],
                    tools: bufferedAPI3Tools, template: [:], dialect: .defaultJSON)
                let progress = ExternalMLXEngine.GenerationProgress()
                let prefill = PromptProcessingProgress()
                let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
                let pass = ContextInspectionPass(recorder: recorder, id: recorder.begin(backend: "External MLX"))
                let stream = try await session.chatStream(messages: [], parameters: .init(), template: [:],
                    contextLimit: 8192, prompt: prompt, promptProgress: prefill, generationProgress: progress,
                    inspection: pass)
                var observed: [String] = []
                var failure: Error?
                var finished = false
                let consumer = Task { @MainActor in
                    do {
                        for try await event in stream {
                            switch event {
                            case .chunk(let text): observed.append("text:" + text)
                            case .toolCall(let call): observed.append("tool:" + call.function.name)
                            case .info: observed.append("done")
                            }
                        }
                    } catch { failure = error }
                    finished = true
                }
                let prefillDeadline = ContinuousClock.now.advanced(by: .seconds(3))
                while prefill.percentage == nil, !finished, ContinuousClock.now < prefillDeadline {
                    try await Task.sleep(for: .milliseconds(10))
                }
                XCTAssertEqual(prefill.percentage, 50)
                let preparing = try XCTUnwrap(recorder.snapshot.generationMetrics?.last)
                XCTAssertEqual(preparing.cachedTokens, 900)
                XCTAssertEqual(preparing.newTokens, 100)
                XCTAssertEqual(preparing.reasoningTokens, 0)
                XCTAssertEqual(preparing.answerAndToolTokens, 0)
                XCTAssertEqual(preparing.cacheBreakAtToken, 42)
                XCTAssertFalse(progress.hasStarted, "A stale generation ID is not current decode activity")
                XCTAssertTrue(observed.isEmpty)
                try Data().write(to: URL(fileURLWithPath: gate.path + ".tokens"))
                let decodeDeadline = ContinuousClock.now.advanced(by: .seconds(3))
                while !progress.hasStarted, !finished, ContinuousClock.now < decodeDeadline {
                    try await Task.sleep(for: .milliseconds(10))
                }
                if ending == "phase-invalid" {
                    await consumer.value
                    XCTAssertFalse(progress.hasStarted)
                    XCTAssertTrue(observed.isEmpty)
                    if case .invalidStream? = failure as? ExternalAgentProtocol.Failure { }
                    else { XCTFail("Expected invalid stream, got \(String(describing: failure))") }
                } else {
                    XCTAssertTrue(progress.hasStarted, "The valid buffered token must end the Reading phase before Done")
                    XCTAssertNil(prefill.percentage)
                    // Give the public consumer a scheduling turn while Done is
                    // deliberately held: neither raw text nor a tool may escape.
                    try await Task.sleep(for: .milliseconds(30))
                    XCTAssertFalse(finished)
                    XCTAssertTrue(observed.isEmpty)
                    let decoding = try XCTUnwrap(recorder.snapshot.generationMetrics?.last)
                    XCTAssertEqual(decoding.reasoningTokens, 1)
                    XCTAssertEqual(decoding.answerAndToolTokens, 0)
                    XCTAssertEqual(decoding.tokensPerSecond, 10,
                        "Raw token timing must reach Runtime details while API3 output remains buffered")
                    if ending == "stop" { await session.stop() }
                    else { try Data().write(to: URL(fileURLWithPath: gate.path + ".done")) }
                    await consumer.value
                    if ending == "stop" {
                        XCTAssertTrue(failure is CancellationError)
                        XCTAssertTrue(observed.isEmpty, "Stop must discard even the worker's late valid token")
                        let metrics = try XCTUnwrap(recorder.snapshot.generationMetrics?.last)
                        XCTAssertEqual(metrics.generationTokens, 2)
                        XCTAssertEqual(metrics.reasoningTokens, 2, "Joined late tokens still count despite Stop suppressing display")
                        XCTAssertEqual(metrics.answerAndToolTokens, 0)
                        XCTAssertEqual(try XCTUnwrap(metrics.reasoningSeconds), 0.3, accuracy: 0.000001)
                        XCTAssertFalse(metrics.completed)
                    } else {
                        XCTAssertNil(failure)
                        XCTAssertEqual(observed, ["tool:read_file", "done"], "A duplicated raw event must not duplicate output")
                        XCTAssertEqual(recorder.snapshot.generationMetrics?.last?.tokensPerSecond, 10,
                            "A terminal reply without a timing field must retain measured token timing")
                    }
                }
                XCTAssertFalse(progress.hasStarted)
                await session.resetSession()
                progress.recordValidatedToken()
                XCTAssertFalse(progress.hasStarted, "Terminal/reset closes this pass permanently")
            } catch { await session.shutdown(); throw error }
            await session.shutdown()
        }
    }

    func testWorkerProgramKeepsItsLoadBearingRules() {
        let program = ExternalMLXEngine.workerProgram
        XCTAssertTrue(program.contains("builtins.input = _no_input"),
                      "transformers must never be able to ask the app's stdin")
        XCTAssertTrue(program.contains("custom_code_not_confirmed"),
                      "the app is the only gate on a package's own model code")
        XCTAssertTrue(program.contains("sys.stdout = sys.stderr"),
                      "stray library output must not corrupt the protocol")
    }

    func testWorkerSessionResetReleasesLiveCacheAndCheckpointWithoutLoadingAModel() async throws {
        let source = Data(ExternalMLXEngine.workerProgram.utf8).base64EncodedString()
        let script = """
            import ast, base64, gc, sys, types, weakref
            program = base64.b64decode("\(source)").decode()
            function = next(node for node in ast.parse(program).body
                            if isinstance(node, ast.FunctionDef) and node.name == 'op_reset_session')
            class Cache: pass
            live, checkpoint = Cache(), Cache()
            references = [weakref.ref(live), weakref.ref(checkpoint)]
            state = {'prompt_cache': {'tokens': [11, 22, 33], 'live': live,
                                     'checkpoint': ([11], checkpoint)},
                     'cache_note': 'retained', 'last_cache_bytes': 123}
            del live, checkpoint
            calls = []
            core = types.ModuleType('mlx.core')
            def clear_cache():
                assert all(reference() is None for reference in references)
                calls.append('cleared')
            core.clear_cache = clear_cache
            mlx = types.ModuleType('mlx'); mlx.core = core
            sys.modules['mlx'] = mlx; sys.modules['mlx.core'] = core
            namespace = {'state': state}
            exec(compile(ast.Module(body=[function], type_ignores=[]), '<reset>', 'exec'), namespace)
            assert namespace['op_reset_session']({}) == {'ok': True}
            assert state == {} and calls == ['cleared']
            print('reset released live cache and checkpoint')
            """
        let result = await ExternalMLXEngine.runProcess(URL(fileURLWithPath: "/usr/bin/python3"), ["-c", script])
        switch result {
        case .success(let data):
            XCTAssertEqual(String(decoding: data, as: UTF8.self), "reset released live cache and checkpoint\n")
        case .failure(let error):
            XCTFail("The isolated reset function failed: \(error)")
        }
    }

    /// Opt-in: a real engine loads a real package and streams an answer.
    func testRealEngineSessionGeneratesFromAPackage() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let engine = environment["LLMINI_MLX_ENGINE_ROOT"],
              let package = environment["LLMINI_MLX_ENGINE_PACKAGE"]
        else { throw XCTSkip("Explicit external MLX engine and package required") }
        let session = try ExternalMLXEngine.Session.start(in: .init(root: URL(fileURLWithPath: engine)))
        addTeardownBlock { await session.shutdown() }

        let loaded = try await session.load(package: URL(fileURLWithPath: package))
        XCTAssertFalse(loaded.architecture.isEmpty)
        XCTAssertGreaterThan(loaded.seconds, 0)

        var text = ""
        var finish: ExternalMLXEngine.Event?
        for await event in await session.generate(
            messages: [["role": "user", "content": "Answer in one short sentence: what is a local language model?"]],
            maximumTokens: 24
        ) {
            switch event {
            case .token(let chunk): text += chunk
            case .finished: finish = event
            }
        }
        XCTAssertFalse(text.isEmpty, "the engine must stream an answer")
        guard case .finished(let tokens, _, let stopped) = finish else {
            return XCTFail("the stream must end with a receipt, got \(String(describing: finish))")
        }
        XCTAssertGreaterThan(tokens, 0)
        XCTAssertFalse(stopped)

        try await session.unload()
        await session.shutdown()
    }

    /// Opt-in: a real package that builds itself from its own code is refused
    /// until the owner confirms that exact package.
    func testRealEngineRefusesAPackageCarryingItsOwnCode() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let engine = environment["LLMINI_MLX_ENGINE_ROOT"],
              let package = environment["LLMINI_MLX_ENGINE_CUSTOM_PACKAGE"]
        else { throw XCTSkip("Explicit external MLX engine and custom-code package required") }
        let session = try ExternalMLXEngine.Session.start(in: .init(root: URL(fileURLWithPath: engine)))
        addTeardownBlock { await session.shutdown() }
        do {
            _ = try await session.load(package: URL(fileURLWithPath: package))
            XCTFail("An unconfirmed package with its own model code must not load")
        } catch ExternalMLXEngine.SessionError.customCodeNotConfirmed(let file) {
            XCTAssertTrue(file.hasSuffix(".py"), file)
        }
        await session.shutdown()
    }

    /// Opt-in: describes a real engine environment instead of a fake one.
    func testUpdatedWorkerStartsAndReportsMemoryWithoutLoadingAModel() async throws {
        guard let path = ProcessInfo.processInfo.environment["LLMINI_MLX_ENGINE_ROOT"] else {
            throw XCTSkip("Requires an explicitly installed external engine")
        }
        let source = Data(ExternalMLXEngine.workerProgram.utf8).base64EncodedString()
        let script = """
            import base64, io, sys
            sys.stdin = io.StringIO('{"id":1,"op":"memory_status"}\\n{"id":2,"op":"reset_session"}\\n{"id":3,"op":"shutdown"}\\n')
            exec(base64.b64decode('\(source)').decode(), globals())
            """
        let executable = URL(fileURLWithPath: path).appendingPathComponent("bin/python3")
        let result = await ExternalMLXEngine.runProcess(executable, ["-u", "-c", script], timeout: 30)
        switch result {
        case .success(let data):
            let events = try String(decoding: data, as: UTF8.self).split(separator: "\n").map {
                try XCTUnwrap(JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any])
            }
            XCTAssertEqual(events.first?["event"] as? String, "ready")
            XCTAssertTrue(events.contains { $0["id"] as? Int == 1 && $0["allocator_active_bytes"] is NSNumber })
            XCTAssertTrue(events.contains { $0["id"] as? Int == 2 && $0["ok"] as? Bool == true })
            XCTAssertEqual(events.last?["event"] as? String, "shutdown")
        case .failure(let error): XCTFail("The updated worker did not start: \(error)")
        }
    }

    func testRealEngineDescribesItself() async throws {
        guard let path = ProcessInfo.processInfo.environment["LLMINI_MLX_ENGINE_ROOT"] else {
            throw XCTSkip("Explicit external MLX engine required")
        }
        let status = await ExternalMLXEngine.status(of: .init(root: URL(fileURLWithPath: path)))
        guard case .installed(let description) = status else {
            return XCTFail("Expected an installed engine, got \(status)")
        }
        XCTAssertFalse(description.mlxLM.isEmpty)
        XCTAssertGreaterThan(description.architectures.count, 50)
        XCTAssertTrue(description.builds("qwen3_5"))
        XCTAssertTrue(description.builds("k2_horizon_mova") || description.builds("kimi_k25"),
                      "The engine should know architectures the Swift registry does not")
    }
}

extension ExternalMLXEngineTests {
    @MainActor
    func testExplicitExternalPickerSelectionSavesChatWithModelAndRollsBackFailure() async throws {
        let root = try makeRoot()
        var (model, _) = try chatFixture(root)
        model.externalEngine?.confirmed = true
        let store = try ChatStore(unavailableReason: "External mode transition fixture")
        let thread = try store.createThread(mode: .temporary)
        thread.projectPath = root.path
        ProjectAccessPolicy.apply(.allowCommands, to: thread)
        thread.councilEnabled = true
        let owners = try DualModelRuntimeOwners(store: store,
            appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas")),
            sharedMemoryStore: PersistentMemoryStore())
        do {
            let routing = ChatModelRouting(owners: owners, store: store)
            let before = ChatSettingsSnapshot(thread)
            XCTAssertThrowsError(try routing.select(model, use: .single, for: thread))
            XCTAssertEqual(ChatSettingsSnapshot(thread), before)
            store.persistence.simulateSaveFailure(operation: "save chat model choice")
            XCTAssertThrowsError(try routing.select(model, use: .single, for: thread, switchToChat: true))
            XCTAssertEqual(ChatSettingsSnapshot(thread), before)
            XCTAssertNil(thread.modelChoiceData)
            XCTAssertEqual(routing.revision, 0)
            try routing.select(model, use: .single, for: thread, switchToChat: true)
            XCTAssertEqual(try routing.choice(for: thread)?.modelIdentifier, model.id)
            XCTAssertFalse(thread.agentMode)
            XCTAssertFalse(thread.councilEnabled)
            XCTAssertFalse(thread.projectContextEnabled)
            XCTAssertEqual(ProjectAccessPolicy.intent(for: thread), .chatOnly)
            XCTAssertEqual(thread.projectPath, root.path)
            XCTAssertFalse(owners.primary.runtime.engine.isModelLoaded)
            try await owners.shutdown()
        } catch {
            try await owners.shutdown()
            throw error
        }
    }

    private func chatFixture(_ root: URL, behavior: String = "normal", contextWindow: Int? = 8192,
                             promptTokens: Int = 10, recordsGeneration: Bool = false) throws -> (DiscoveredModel, ModelPackageInspection) {
        let package = root.appendingPathComponent("package")
        try FileManager.default.createDirectory(at: package, withIntermediateDirectories: true)
        var config: [String: Any] = ["model_type": "external_fixture", "model_file": "model.py"]
        if recordsGeneration {
            config.merge(["num_hidden_layers": 32, "num_attention_heads": 16,
                "num_key_value_heads": 4, "head_dim": 256, "dtype": "bfloat16"]) { _, new in new }
        }
        if let contextWindow { config["max_position_embeddings"] = contextWindow }
        try JSONSerialization.data(withJSONObject: config).write(to: package.appendingPathComponent("config.json"))
        try Data("# confirmed package code\n".utf8).write(to: package.appendingPathComponent("model.py"))
        try Data("weights".utf8).write(to: package.appendingPathComponent("model.safetensors"))
        let description = #"{"executable":"/fixture/python3","python":"3.12","mlx":"0.32","mlx_lm":"0.31","architectures":["external_fixture"]}"#
        _ = try installFakeInterpreter(in: root, script: """
            #!/usr/bin/python3
            import json, os, sys, time
            if 'MODEL_REMAPPING' in sys.argv[-1]:
                print('\(description)', flush=True)
                sys.exit(0)
            counted = 0
            for line in sys.stdin:
                r = json.loads(line)
                op = r['op']
                if \(recordsGeneration ? "True" : "False"):
                    with open('\(root.path)/control-requests.jsonl', 'a') as log:
                        log.write(json.dumps({'op': op, 'pid': os.getpid()}) + '\\n')
                answer = {'id': r.get('id'), 'ok': True}
                if op == 'load':
                    if '\(behavior)' == 'load_wait':
                        time.sleep(120)
                    answer.update(architecture='external_fixture', seconds=0.1, custom_code=True)
                elif op == 'count':
                    counted += 1
                    if '\(behavior)' == 'count_wait' and counted == 1:
                        time.sleep(2)
                    answer.update(prompt_tokens=\(promptTokens))
                elif op == 'generate':
                    if \(recordsGeneration ? "True" : "False"):
                        with open('\(root.path)/generation-requests.jsonl', 'a') as log:
                            log.write(json.dumps(r) + '\\n')
                    if '\(behavior)' == 'failure':
                        answer.update(ok=False, error='fixture_failure', detail='decode failed')
                    elif '\(behavior)' == 'wait':
                        time.sleep(120)
                    else:
                        if '\(behavior)' == 'stderr':
                            sys.stderr.write('diagnostic' * 100000); sys.stderr.flush()
                        print(json.dumps({'id': r['id'], 'event': 'token',
                            'text': '|'.join(m['content'] for m in r['messages'])}), flush=True)
                        answer.update(tokens=3, prompt_tokens=10, seconds=0.1, event='done', stopped=False)
                elif op == 'reset_session' and '\(behavior)' == 'reset_failure':
                    answer.update(ok=False, error='fixture_reset_failure', detail='reset failed')
                elif op == 'shutdown':
                    break
                print(json.dumps(answer), flush=True)
            """)
        let inspection = ModelPackageInspection(canonicalURL: package, format: .mlxSafetensors,
            architecture: "external_fixture", kind: .llm, capabilities: .init(contextWindow: contextWindow),
            weightLayout: .single("model.safetensors"), sizeBytes: 7,
            incompatibilities: [.requiresCustomModelCode("model.py")], preOpensThinking: false,
            directEntryCount: 3, isModelPackage: true)
        var model = DiscoveredModel(inspection: inspection)
        let details = try JSONDecoder().decode(ExternalMLXEngine.Description.self, from: Data(description.utf8))
        model.externalEngine = try XCTUnwrap(ExternalMLXEngine.chatBinding(for: model, layout: .init(root: root), description: details))
        return (model, inspection)
    }

    /// A transport fixture only: tool execution still goes through the real
    /// controller, frozen manifest, project policy and owner approval surface.
    func agentFixture(_ root: URL, overflow: Bool = false, mode: String = "files", recordsReasoning: Bool = false) throws -> (DiscoveredModel, ModelPackageInspection) {
        let original = try adapterFixture(in: root)
        let package = root.appendingPathComponent("model")
        try FileManager.default.createDirectory(at: package, withIntermediateDirectories: true)
        try Data(#"{"model_type":"test","schema_version":2,"components":{"text":true},"requires_runtime":"runtime.py"}"#.utf8)
            .write(to: package.appendingPathComponent("config.json"))
        try Data("weights".utf8).write(to: package.appendingPathComponent("model.safetensors"))
        try Data("reviewed fixture template".utf8).write(to: package.appendingPathComponent("chat_template.jinja"))
        let capability = ExternalAgentProtocol.Capability(dialect: ["buffered", "history", "deliver", "deliver-prefill", "deliver-reasoning", "deliver-race", "repetition"].contains(mode) ? .tokenizer : .qwenXML,
            templateSHA256: try XCTUnwrap(ExternalAgentProtocol.templateDigest(at: package)))
        let manifest = ExternalModelAdapters.Manifest(apiVersion: ["buffered", "history", "deliver", "deliver-prefill", "deliver-reasoning", "deliver-race", "repetition"].contains(mode) ? 3 : 2, id: original.manifest.id,
            version: "2.0", name: "Agent transport fixture", matches: original.manifest.matches,
            dependencies: original.manifest.dependencies, agent: capability)
        try JSONEncoder().encode(manifest).write(to: original.directory.appendingPathComponent("manifest.json"))
        let adapter = try ExternalModelAdapters.read(original.directory)
        let details = ExternalMLXEngine.Description(executable: "/fixture/python", python: "3.12",
            mlx: "0.32.0", mlxLM: "0.31.3", architectures: ["test"], adapterDigest: adapter.digest,
            adapterVersions: manifest.dependencies, environmentFingerprint: String(repeating: "a", count: 64))
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let encoded = try encoder.encode(details).base64EncodedString()
        _ = try installFakeInterpreter(in: adapter.layout.root, script: """
            #!/usr/bin/python3
            import base64, hashlib, json, os, select, sys, time
            if any('MODEL_REMAPPING' in arg for arg in sys.argv):
                print(base64.b64decode('\(encoded)').decode(), flush=True)
                sys.exit(0)
            step = 0
            counted = None
            def call(name, args):
                return '<tool_call>\\n<function=' + name + '>\\n' + ''.join(
                    '<parameter=' + key + '>\\n' + (value if isinstance(value, str) else json.dumps(value))
                    + '\\n</parameter>\\n' for key, value in args.items()) + '</function>\\n</tool_call>'
            for line in sys.stdin:
                r = json.loads(line)
                op = r['op']
                answer = {'id': r.get('id'), 'ok': True}
                if op == 'load': answer.update(architecture='test', seconds=0.01, custom_code=True)
                elif op == 'count':
                    counted = r.get('prompt')
                    answer.update(prompt_tokens=\(overflow ? 9000 : 100))
                elif op == 'generate':
                    if \(recordsReasoning ? "True" : "False"):
                        with open(os.path.join(os.path.dirname(sys.argv[0]), 'reasoning-requests.jsonl'), 'a') as saved:
                            saved.write(json.dumps(r) + '\\n')
                    if 'prompt' not in r:
                        text = 'CHAT_OK'
                    else:
                        assert counted == r['prompt']
                        names = [t['function']['name'] for t in counted['tools']]
                        assert {'read_file', 'write_file', 'edit_file', 'search', 'terminal',
                                'api_reference', 'ask_user', 'update_plan'}.issubset(names)
                        # N10: fresh Agent runs with a terminal are offered launch_app.
                        assert 'launch_app' in names
                        # Delegation is enabled by default for the current
                        # Agent. This fixture never asks to execute that tool.
                        assert 'delegate_task' in names
                        step += 1
                        # every tool is visible from the first pass; no group selection.
                        if '\(mode)'.startswith('deliver'):
                            assert r.get('interruptible_pass') is True
                            if step == 1:
                                with open(os.path.join(os.path.dirname(sys.argv[0]), 'before-request.json'), 'w') as saved:
                                    json.dump(r['prompt'], saved)
                                text = ('<think>Retain this external thought.' if '\(mode)' == 'deliver-reasoning' else
                                    '' if '\(mode)' == 'deliver-prefill' else
                                    call('write_file', {'path': 'complete.txt', 'content': 'kept'}) if '\(mode)' == 'deliver-race' else
                                    'Retain this external answer.' + call('write_file', {'path': 'complete.txt', 'content': 'kept'})
                                        + '<tool_call><function=write_file><parameter=content>incomplete')
                            else:
                                before = json.load(open(os.path.join(os.path.dirname(sys.argv[0]), 'before-request.json')))
                                assert r['prompt']['messages'][:len(before['messages'])] == before['messages']
                                assert all(any(value in str(m) for m in r['prompt']['messages']) for value in ('First message', 'Second message', 'Third message'))
                                with open(os.path.join(os.path.dirname(sys.argv[0]), 'after-request.json'), 'w') as saved:
                                    json.dump(r['prompt'], saved)
                                text = 'I have retained the completed work.' if step == 2 else 'The requested work is complete.'
                        elif '\(mode)' == 'repetition':
                            assert r.get('detect_repetition') is True
                            assert step <= 3
                            text = 'External partial ' + '<tool_call><function=write_file><parameter=content>' + '01234' * 700
                        elif '\(mode)' == 'history':
                            with open(os.path.join(os.path.dirname(sys.argv[0]), 'history-request.json'), 'w') as saved:
                                json.dump(r['prompt'], saved)
                            text = 'The previous build failed; no new action was performed.'
                        elif '\(mode)' == 'command':
                            if step == 1: text = call('terminal', {'command': 'head -n 1 source.txt'})
                            else: text = 'The command observation completes this task.'
                        elif step == 1: text = call('read_file', {'path': 'source.txt'})
                        elif step == 2:
                            assert any(m['role'] == 'tool' and 'source-marker-' in m['content'] for m in counted['messages'])
                            assert 'write_file' in names
                            path = '../outside.txt' if '\(mode)' == 'escape' else 'link.txt' if '\(mode)' == 'symlink' else 'result.txt'
                            text = call('write_file', {'path': path, 'content': 'EXACT_AGENT_BYTES\\n'})
                        elif step == 3: text = call('read_file', {'path': 'result.txt'})
                        else: text = 'The observed tool results complete this task.'
                    if r.get('prompt_progress'):
                        print(json.dumps({'id': r['id'], 'event': 'prompt_progress',
                            'processed_tokens': 50, 'prompt_tokens': 100}), flush=True)
                    print(json.dumps({'id': r['id'], 'event': 'token', 'text': text, 'sequence': 0}), flush=True)
                    answer.update(event='done', tokens=12, prompt_tokens=100, sequence=1, finish_reason='stop')
                    if '\(mode)' == 'repetition':
                        kept = 'External partial ' + '<tool_call><function=write_file><parameter=content>' + '01234'
                        answer.update(stopped=True, tokens=3072, reused_tokens=90,
                            cache_retention='external_checkpoint', retained_prefix_tokens=90,
                            repetition={'detector': 'exact', 'period': 5, 'cycles': 614, 'units_cut': 3067,
                                'unit': 'tokens', 'zone': 'tool_arguments', 'cut_byte': len(kept.encode())})
                        answer['codec_prefix_response'] = {'version': 3, 'codec': 'prefix-qwen3_coder',
                            'rawSHA256': hashlib.sha256(kept.encode()).hexdigest(), 'visible': 'External partial ', 'functions': []}
                    if '\(mode)' == 'history':
                        answer['codec_response'] = {'version': 3, 'codec': 'qwen3_coder',
                            'rawSHA256': hashlib.sha256(text.encode()).hexdigest(),
                            'visible': text, 'functions': []}
                    if '\(mode)'.startswith('deliver'):
                        answer['codec_response'] = {'version': 3, 'codec': 'qwen3_coder',
                            'rawSHA256': hashlib.sha256(text.encode()).hexdigest(), 'visible': text, 'functions': []}
                        answer['reused_tokens'] = 90
                        if step == 1:
                            deadline = time.monotonic() + 20
                            while time.monotonic() < deadline:
                                if select.select([sys.stdin], [], [], 0.01)[0]:
                                    control = json.loads(sys.stdin.readline())
                                    if control['op'] in ('stop', 'shutdown'):
                                        assert control.get('preserve_checkpoint') is True
                                        answer['stopped'] = '\(mode)' != 'deliver-race'
                                        if '\(mode)' == 'deliver-race':
                                            answer['codec_response']['functions'] = [{'name': 'write_file', 'arguments': {'path': 'complete.txt', 'content': 'kept'}}]
                                        answer['codec_prefix_response'] = {'version': 3, 'codec': 'prefix-qwen3_coder',
                                            'rawSHA256': hashlib.sha256(text.encode()).hexdigest(), 'visible': '',
                                            'functions': [{'name': 'write_file', 'arguments': {'path': 'complete.txt', 'content': 'kept'}}]
                                                if '\(mode)' == 'deliver' else []}
                                        break
                    if '\(mode)' == 'buffered':
                        answer['codec_response'] = {'version': 3, 'codec': 'qwen3_coder',
                            'rawSHA256': hashlib.sha256(text.encode()).hexdigest(), 'visible': '',
                            'functions': [{'name': 'read_file', 'arguments': {'path': 'source.txt'}}]}
                        # Hold terminal validation while the real controller
                        # observes decode activity. Stop is still acknowledged.
                        deadline = time.monotonic() + 20
                        while time.monotonic() < deadline:
                            if select.select([sys.stdin], [], [], 0.01)[0]:
                                control = json.loads(sys.stdin.readline())
                                if control['op'] in ('stop', 'shutdown'):
                                    answer['stopped'] = True
                                    break
                elif op == 'shutdown': break
                print(json.dumps(answer), flush=True)
            """)
        let inspection = ModelPackageInspection(canonicalURL: package, format: .mlxSafetensors,
            architecture: "test", kind: .llm, capabilities: .init(contextWindow: 8192),
            weightLayout: .single("model.safetensors"), sizeBytes: 7,
            incompatibilities: [.requiresDedicatedRuntime("runtime.py")], preOpensThinking: false,
            directEntryCount: 3, isModelPackage: true)
        var model = DiscoveredModel(inspection: inspection)
        model.externalEngine = try XCTUnwrap(ExternalMLXEngine.chatBinding(for: model,
            layout: adapter.layout, description: details))
        model.externalEngine?.confirmed = true
        XCTAssertNotNil(model.externalEngine?.agent)
        return (model, inspection)
    }

    @MainActor
    func testExternalCanonicalHistoryHonorsBoundsCompactionExclusionsAndProvenance() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try ChatStore(unavailableReason: "Canonical history boundary fixture")
        defer { try? store.shutdown() }
        let thread = try store.createThread(mode: .temporary)
        thread.projectPath = root.path
        let controller = ChatController(persistence: store.persistence)
        let record = seedCanonicalFollowUp(thread: thread, workspace: root)
        let write = try XCTUnwrap(thread.messages.first { $0.toolName == "write_file" })
        let build = try XCTUnwrap(thread.messages.first { $0.toolName == "run_project_command" })
        func history(_ limit: Int = 0, excluding: Set<ObjectIdentifier> = []) throws -> ChatController.RehydrationHistory {
            try controller.rehydrationHistory(thread: thread, excludingUserMessage: nil, excluding: nil,
                limit: limit, includingCanonicalAgentTools: true, excludingAdditionalMessages: excluding)
        }
        let ordinary = try controller.rehydrationHistory(thread: thread, excludingUserMessage: nil, excluding: nil, limit: 0)
        XCTAssertFalse(ordinary.messages.contains { $0.role == .tool }, "Native/chat semantics remain unchanged")
        let bounded = try history(3)
        XCTAssertEqual(bounded.messages.count, 3)
        XCTAssertEqual(bounded.messages.first?.content, record.goal)
        XCTAssertTrue(bounded.messages.last?.content.contains("BUILD_FAILED_CANARY") == true)
        XCTAssertTrue(bounded.wasTruncated)
        XCTAssertEqual(try history(excluding: [ObjectIdentifier(write)]).messages.filter { $0.role == .tool }.count, 1)
        thread.compactedThroughTimestamp = write.timestamp
        let compacted = try history()
        XCTAssertEqual(compacted.messages.filter { $0.role == .tool }.count, 1)
        XCTAssertFalse(compacted.messages.contains { $0.content == record.goal }, "Compaction cutoff also applies to the reserved goal")
        thread.compactedThroughTimestamp = nil
        build.toolCallIdentifier = UUID().uuidString
        XCTAssertEqual(try history().messages.filter { $0.role == .tool }.count, 1, "No call may be inferred from a UI preview")
        build.toolCallIdentifier = record.runtimeState?.canonicalToolExchanges.last?.call.id.uuidString
        let savedState = try XCTUnwrap(record.runtimeState)
        var oversized = savedState
        let oldWrite = try XCTUnwrap(oversized.contextStateStorage?.exchanges.first)
        oversized.contextStateStorage?.exchanges[0] = .init(call: .init(id: oldWrite.call.id,
            name: oldWrite.call.name, arguments: ["content": .string(String(repeating: "x", count: ChatContentPolicy.maxHistoryBytes))]),
            result: oldWrite.result, startedAt: oldWrite.startedAt)
        record.runtimeState = oversized
        let byteBounded = try history()
        XCTAssertEqual(byteBounded.messages.filter { $0.role == .tool }.count, 1)
        XCTAssertTrue(byteBounded.messages.contains { $0.content.contains("BUILD_FAILED_CANARY") })
        XCTAssertTrue(byteBounded.wasTruncated)
        record.runtimeState = savedState
        write.toolTaskIdentifier = UUID().uuidString
        XCTAssertEqual(try history().messages.filter { $0.role == .tool }.count, 1, "A supplied foreign task ID must be rejected")
        write.toolTaskIdentifier = record.id.uuidString
        let duplicate = AgentRunRecord(kind: "agent", goal: record.goal, status: .cancelled, thread: thread)
        duplicate.createdAt = record.createdAt
        duplicate.runtimeState = record.runtimeState
        thread.runRecords.append(duplicate)
        XCTAssertEqual(try history().messages.filter { $0.role == .tool }.count, 1, "Ambiguous taskless build cards are not rehydrated")
        thread.projectPath = root.appendingPathComponent("another-project").path
        XCTAssertFalse(try history().messages.contains { $0.role == .tool })
    }

    @MainActor
    func testExternalFollowUpSubmitsCanonicalWriteAndFailedBuildWithoutReexecution() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            let (model, inspection) = try agentFixture(root, mode: "history")
            let workspace = root.appendingPathComponent("project")
            try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
            let store = try ChatStore(unavailableReason: "External canonical follow-up fixture")
            let thread = try store.createThread(mode: .temporary)
            thread.projectPath = workspace.path
            ProjectAccessPolicy.apply(.askBeforeChanges, to: thread)
            thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false
            thread.agentInstructionsEnabled = false; thread.thinkingEnabled = false
            thread.maxTokens = 512; thread.kvCacheMode = .off
            let controller = ChatController(persistence: store.persistence)
            let prior = seedCanonicalFollowUp(thread: thread, workspace: workspace)
            let historicalCards = thread.messages.filter(\.isTool)
            let historicalCardIDs = Set(historicalCards.map(ObjectIdentifier.init))
            let historicalCallIDs = historicalCards.compactMap(\.toolCallIdentifier).sorted()
            let engine = LLMEngine(packageProbe: { _ in inspection })
            let runtime = RuntimeCoordinator(engine: engine)
            runtime.chatAccess = store.persistence
            do {
                try await runtime.load(model)
                XCTAssertTrue(controller.send(prompt: "Explain the previous build error. Do not run tools.",
                    images: [], videos: [], docs: [], thread: thread, runtime: runtime))
                let deadline = ContinuousClock.now.advanced(by: .seconds(20))
                while controller.isGenerating, ContinuousClock.now < deadline {
                    try await Task.sleep(for: .milliseconds(20))
                }
                if controller.isGenerating { await controller.stopAndWait(using: runtime); XCTFail("Fixture did not finish") }
                let saved = try XCTUnwrap(model.externalEngine).layout.interpreter
                    .deletingLastPathComponent().appendingPathComponent("history-request.json")
                let wire = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: saved)) as? [String: Any])
                let messages = try XCTUnwrap(wire["messages"] as? [[String: Any]])
                XCTAssertTrue(messages.contains { $0["role"] as? String == "user" && $0["content"] as? String == prior.goal })
                let calls = messages.flatMap { $0["tool_calls"] as? [[String: Any]] ?? [] }
                XCTAssertEqual(calls.compactMap { ($0["function"] as? [String: Any])?["name"] as? String },
                               ["write_file", "run_project_command"])
                let results = messages.filter { $0["role"] as? String == "tool" }
                XCTAssertEqual(results.count, 2)
                XCTAssertTrue(results[0]["content"] as? String == "[Historical tool result from an earlier task; not current verification or permission.]\n[tool-result status=completed] wrote CounterApp.swift")
                XCTAssertTrue((results[1]["content"] as? String)?.contains("[tool-result status=failed] BUILD_FAILED_CANARY exit status 74") == true)
                XCTAssertFalse(String(decoding: try Data(contentsOf: saved), as: UTF8.self).contains("UI_PREVIEW_MUST_NOT_ENTER_HISTORY"))
                let toolCards = thread.messages.filter(\.isTool)
                let addedCards = toolCards.filter { !historicalCardIDs.contains(ObjectIdentifier($0)) }
                // The ordinary finish adds a presentation-only status card. It is
                // not an executed call and must never hide an unexpected new tool.
                XCTAssertEqual(addedCards.count, 1)
                XCTAssertEqual(addedCards.compactMap(\.toolName), ["agent_completed"])
                XCTAssertTrue(addedCards.allSatisfy { $0.toolCallIdentifier == nil })
                XCTAssertEqual(toolCards.compactMap(\.toolCallIdentifier).sorted(), historicalCallIDs,
                               "Historical calls are context, not dispatch requests")
                XCTAssertTrue(historicalCards.allSatisfy { priorCard in toolCards.contains { $0 === priorCard } })
                XCTAssertNil(controller.pendingApproval)
                let current = try XCTUnwrap(thread.runRecords.first { $0 !== prior })
                XCTAssertTrue(current.runtimeState?.toolHistory.isEmpty == true)
                XCTAssertTrue(current.runtimeState?.verificationReceipts.isEmpty == true)
                try await runtime.unload()
                try store.shutdown()
            } catch {
                await controller.stopAndWait(using: runtime)
                try? await runtime.unload(); try? store.shutdown()
                throw error
            }
        }
    }

    @MainActor
    private func seedCanonicalFollowUp(thread: ChatThread, workspace: URL) -> AgentRunRecord {
        let origin = Date().addingTimeInterval(-60)
        let goal = "Create CounterApp.swift and build the app."
        let user = StoredMessage(role: "user", content: goal, timestamp: origin)
        thread.messages.append(user)
        let record = AgentRunRecord(kind: "agent", goal: goal, status: .cancelled, thread: thread)
        record.createdAt = origin.addingTimeInterval(1)
        var state = AgentRuntime.AgentState(id: record.id, task: goal)
        state.workspaceRootPathStorage = workspace.path
        let calls: [AgentRuntime.ToolCall] = [
            .init(name: "write_file", arguments: ["path": .string("CounterApp.swift"), "content": .string("import SwiftUI")]),
            .init(name: "run_project_command", arguments: ["kind": .string("xcodebuild"), "action": .string("build")])
        ]
        for (index, call) in calls.enumerated() {
            let timestamp = origin.addingTimeInterval(Double(index + 2))
            let content = index == 0 ? "[tool-result status=completed] wrote CounterApp.swift"
                : "[tool-result status=failed] BUILD_FAILED_CANARY exit status 74"
            let result = AgentRuntime.ToolResult(callID: call.id, toolName: call.name, content: content,
                error: nil, startedAt: timestamp, finishedAt: timestamp, attempt: 1, wasTruncated: false,
                outcomeKind: index == 0 ? .succeeded : .failed)
            state.contextStateStorage?.exchanges.append(.init(call: call, result: result, startedAt: timestamp))
            let card = StoredMessage(role: "tool", content: "UI_PREVIEW_MUST_NOT_ENTER_HISTORY", timestamp: timestamp)
            card.toolName = call.name
            card.toolTaskIdentifier = index == 0 ? record.id.uuidString : nil
            card.toolRunIdentifier = UUID().uuidString; card.toolCallIdentifier = call.id.uuidString
            card.toolRequestText = "UI_PREVIEW_MUST_NOT_ENTER_HISTORY"
            card.toolDiffText = "UI_PREVIEW_MUST_NOT_ENTER_HISTORY"
            card.toolResultingFileText = "UI_PREVIEW_MUST_NOT_ENTER_HISTORY"
            thread.messages.append(card)
        }
        record.runtimeState = state
        thread.runRecords.append(record)
        thread.messages.append(StoredMessage(role: "assistant", content: "_(stopped)_", timestamp: origin.addingTimeInterval(5)))
        return record
    }

    @MainActor
    func testExternalAgentShowsComposingWhileValidatedAPI3OutputRemainsBuffered() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            let (model, inspection) = try agentFixture(root, mode: "buffered")
            let workspace = root.appendingPathComponent("project")
            try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
            try Data("PRIVATE_FILE_BYTES".utf8).write(to: workspace.appendingPathComponent("source.txt"))
            let store = try ChatStore(unavailableReason: "Buffered external activity fixture")
            let thread = try store.createThread(mode: .temporary)
            thread.projectPath = workspace.path
            ProjectAccessPolicy.apply(.askBeforeChanges, to: thread)
            thread.workspaceAccessMode = .trustReads
            thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false
            thread.agentInstructionsEnabled = false; thread.thinkingEnabled = false
            thread.maxTokens = 512; thread.kvCacheMode = .off
            let engine = LLMEngine(packageProbe: { _ in inspection })
            let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
            runtime.chatAccess = store.persistence
            let controller = ChatController(persistence: store.persistence)
            do {
                try await runtime.load(model)
                XCTAssertTrue(controller.send(prompt: "Use read_file with path \"source.txt\".",
                    images: [], videos: [], docs: [], thread: thread, runtime: runtime))
                let composing = RunActivityState.composing
                let deadline = ContinuousClock.now.advanced(by: .seconds(8))
                while controller.isGenerating, controller.activity(for: thread)?.state != composing,
                      ContinuousClock.now < deadline {
                    try await Task.sleep(for: .milliseconds(20))
                }
                XCTAssertTrue(controller.isGenerating)
                XCTAssertTrue(engine.liveExternalGenerationProgress.hasStarted)
                XCTAssertEqual(controller.activity(for: thread)?.state, composing)
                XCTAssertFalse(thread.messages.contains { $0.isTool }, "The buffered read cannot execute before Done")
                XCTAssertTrue(thread.messages.filter { !$0.isUser && !$0.isTool }.allSatisfy { $0.content.isEmpty },
                              "Activity must not publish raw tool arguments as assistant content")
                await controller.stopAndWait(using: runtime)
                XCTAssertFalse(engine.liveExternalGenerationProgress.hasStarted)
                XCTAssertFalse(thread.messages.contains { $0.isTool })
                XCTAssertNil(controller.pendingApproval)
                try await runtime.unload()
                try store.shutdown()
            } catch {
                await controller.stopAndWait(using: runtime)
                try? await runtime.unload()
                try? store.shutdown()
                throw error
            }
        }
    }

    @MainActor
    func testBuild293ExternalAgentReasoningTraceKeepsExistingUnlimitedWorkerRoute() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let root = try makeRoot()
            let (model, inspection) = try agentFixture(root, mode: "history", recordsReasoning: true)
            let workspace = root.appendingPathComponent("project")
            try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
            let store = try ChatStore(unavailableReason: "External reasoning fixture")
            let thread = try store.createThread(mode: .temporary)
            thread.projectPath = workspace.path; thread.agentMode = true
            thread.reasoningStrength = .medium; thread.samplingStyleChoiceStorage = "custom"
            thread.agentInstructionsEnabled = false; thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false
            thread.planningEnabled = false; thread.maxTokens = 32; thread.kvCacheMode = .off
            let engine = LLMEngine(packageProbe: { _ in inspection })
            let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(),
                memoryStore: PersistentMemoryStore(globalRootURL: root.appendingPathComponent("memory")))
            runtime.chatAccess = store.persistence
            let controller = ChatController(persistence: store.persistence)
            do {
                try await runtime.load(model)
                XCTAssertTrue(engine.isExternalMLXLoaded)
                XCTAssertFalse(try XCTUnwrap(engine.provider).usesAgentReasoningBudget)
                XCTAssertTrue(controller.send(prompt: "Explain the previous build error. Do not run tools.",
                    images: [], videos: [], docs: [], thread: thread, runtime: runtime))
                let deadline = ContinuousClock.now.advanced(by: .seconds(10))
                while controller.isGenerating, ContinuousClock.now < deadline { try await Task.sleep(for: .milliseconds(10)) }
                XCTAssertFalse(controller.isGenerating)
                if controller.isGenerating { await controller.stopAndWait(using: runtime) }
                _ = try await runtime.runSupervisor.waitForCurrentRun()
                let record = try XCTUnwrap(thread.runRecords.first)
                XCTAssertEqual(record.status, .completed, record.lastError ?? "")
                let state = try XCTUnwrap(record.runtimeState)
                // The line also says which limit the pass ran with. This is the
                // first pass of a project run, so it plans; the worker still has no limit.
                XCTAssertEqual(state.executionTrace.map(\.summary).filter { $0.hasPrefix("Agent reasoning:") },
                    ["Agent reasoning: level=medium budget=none kind=plan"])
                let requests = try Data(contentsOf: XCTUnwrap(model.externalEngine).layout.interpreter
                    .deletingLastPathComponent().appendingPathComponent("reasoning-requests.jsonl"))
                let lines = String(decoding: requests, as: UTF8.self).split(separator: "\n")
                XCTAssertEqual(lines.count, 1)
                let wire = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(try XCTUnwrap(lines.first).utf8)) as? [String: Any])
                XCTAssertNil(wire["reasoning_budget"], "Displaying/tracing limits must not introduce one on the external worker")
                await controller.stopAndWait(using: runtime); try await runtime.unload(); try store.shutdown()
            } catch {
                await controller.stopAndWait(using: runtime); try? await runtime.unload(); try? store.shutdown(); throw error
            }
        }
    }

    @MainActor
    func testExternalAgentUsesRealProjectLoopWithApprovalDenialAndStop() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            for decision in ["allow", "deny", "stop", "command-allow", "command-deny", "escape", "symlink"] {
                let root = try makeRoot()
                let command = decision.hasPrefix("command-")
                let (model, inspection) = try agentFixture(root, mode: command ? "command" : decision)
                let workspace = root.appendingPathComponent("project")
                try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
                let marker = "source-marker-" + UUID().uuidString
                try Data(marker.utf8).write(to: workspace.appendingPathComponent("source.txt"))
                let outside = root.appendingPathComponent("outside.txt")
                try Data("PROTECTED".utf8).write(to: outside)
                try FileManager.default.createSymbolicLink(at: workspace.appendingPathComponent("link.txt"), withDestinationURL: outside)
                let output = workspace.appendingPathComponent("result.txt")
                let store = try ChatStore(unavailableReason: "External Agent isolated transport fixture")
                let thread = try store.createThread(mode: .temporary)
                thread.projectPath = workspace.path
                ProjectAccessPolicy.apply(command ? .allowFileEdits : .askBeforeChanges, to: thread)
                if !command { thread.workspaceAccessMode = .trustReads }
                thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false
                thread.agentInstructionsEnabled = false; thread.thinkingEnabled = false
                thread.maxTokens = 512; thread.kvCacheMode = .off
                let engine = LLMEngine(packageProbe: { _ in inspection })
                let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
                runtime.chatAccess = store.persistence
                let controller = ChatController(persistence: store.persistence)
                try await runtime.load(model)
                XCTAssertFalse(controller.processNextQueuedTurn(in: thread, runtime: runtime))
                XCTAssertNil(controller.agentPersistenceWarning, "An empty queue is ordinary foreground use")
                XCTAssertTrue(controller.send(prompt: command ? "Run the separately approved head command on source.txt in the terminal." : "Read source.txt, create result.txt containing EXACT_AGENT_BYTES and a newline, then read result.txt to verify. Ask before writing.",
                    images: [], videos: [], docs: [], thread: thread, runtime: runtime))
                var approvals = 0
                let deadline = Date().addingTimeInterval(30)
                while controller.isGenerating, Date() < deadline {
                    if let request = controller.pendingApproval {
                        approvals += 1
                        XCTAssertEqual(request.scope, command ? .commandExecution : .fileMutation)
                        XCTAssertFalse(FileManager.default.fileExists(atPath: output.path), "Mutation before approval")
                        if decision == "stop" { await controller.stopAndWait(using: runtime) }
                        else { controller.respond(to: request, approved: decision == "allow" || decision == "command-allow", allowAll: false) }
                    }
                    try await Task.sleep(for: .milliseconds(20))
                }
                if controller.isGenerating { await controller.stopAndWait(using: runtime); XCTFail("External loop timed out") }
                XCTAssertEqual(approvals, ["escape", "symlink"].contains(decision) ? 0 : 1,
                    decision + "\n" + thread.sortedMessages.map(\.content).joined(separator: "\n"))
                if !command { XCTAssertTrue(thread.messages.contains { $0.toolName == "read_file" && $0.content.contains(marker) }) }
                if decision == "command-allow" {
                    XCTAssertTrue(thread.messages.contains { $0.toolName == "terminal" && $0.content.contains(marker) })
                }
                if decision == "command-deny" {
                    XCTAssertFalse(thread.messages.contains { $0.toolName == "terminal" && $0.content.contains(marker) })
                }
                XCTAssertEqual(try Data(contentsOf: outside), Data("PROTECTED".utf8))
                if decision == "allow" {
                    XCTAssertEqual(try Data(contentsOf: output), Data("EXACT_AGENT_BYTES\n".utf8))
                    XCTAssertEqual(thread.messages.filter { $0.toolName == "write_file" }.count, 1)
                    XCTAssertEqual(thread.runRecords.first?.status, .completed)
                } else { XCTAssertFalse(FileManager.default.fileExists(atPath: output.path)) }
                XCTAssertFalse(thread.messages.contains { $0.toolName == "delegate_task" },
                    "A visible delegation capability is not an execution request")
                XCTAssertNil(controller.agentPersistenceWarning, "Finishing a foreground task must not warn about absent queued work")
                XCTAssertFalse(controller.enqueue(prompt: "later", images: [], videos: [], docs: [], scheduledFor: nil,
                    disposition: .afterCurrentRun, thread: thread, runtime: runtime))
                XCTAssertEqual(controller.agentPersistenceWarning, ExternalAgentProtocol.foregroundOnly)
                try await runtime.unload()
                XCTAssertTrue(engine.isModelLifecycleFullyReleased)
                try store.shutdown()
                // SwiftData fixture graph can retain handles until the host exits.
            }
        }
    }

    @MainActor
    func testExternalAgentRejectsCountedContextBeforeGenerationAndRevokesEnvironmentDrift() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            let (model, inspection) = try agentFixture(root, overflow: true)
            let engine = LLMEngine(packageProbe: { _ in inspection })
            let runtime = RuntimeCoordinator(engine: engine)
            try await runtime.load(model)
            do {
                _ = try await engine.fullHistoryAgentPassStream(system: "Rules", messages: [.user("read")],
                    tools: [], parameters: .init(), thinkingEnabled: false, reasoningStrength: .none)
                XCTFail("Actual external count plus output must fit context")
            } catch { XCTAssertTrue(String(describing: error).contains("context"), String(describing: error)) }
            let binding = try XCTUnwrap(model.externalEngine)
            var description = binding.description
            description.environmentFingerprint = String(repeating: "b", count: 64)
            let changed = ExternalMLXEngine.ChatBinding(layout: binding.layout, description: description,
                packageFingerprint: binding.packageFingerprint, customCodeFile: binding.customCodeFile, agent: binding.agent)
            XCTAssertNotEqual(changed.consentKey, binding.consentKey)
            XCTAssertFalse(changed.isAuthorized)
            let executable = binding.layout.interpreter
            let text = try String(contentsOf: executable, encoding: .utf8)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            let old = try encoder.encode(binding.description).base64EncodedString()
            let new = try encoder.encode(description).base64EncodedString()
            try text.replacingOccurrences(of: old, with: new).write(to: executable, atomically: false, encoding: .utf8)
            do { _ = try await engine.revalidateLoadedModelContinuity(); XCTFail("Changed environment remained authorized") }
            catch { }
            try await runtime.unload()
            XCTAssertTrue(engine.isModelLifecycleFullyReleased)
        }
    }

    func testAgentCompatibilityRequiresTemplateDependenciesAndInterfaceTwoWhileOldAdapterKeepsChat() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let (model, _) = try agentFixture(root)
        let binding = try XCTUnwrap(model.externalEngine)
        let adapter = try XCTUnwrap(binding.layout.adapter)
        XCTAssertEqual(ModelUsagePresentation(model: model).modes, [.chat, .agent])
        XCTAssertEqual(model.runtimeCapabilities.toolCalling, .declared)
        XCTAssertNoThrow(try ExternalAgentProtocol.validate(model: model, agent: true))
        for options in [(true, false, false), (false, true, false), (false, false, true)] {
            XCTAssertThrowsError(try ExternalAgentProtocol.validate(model: model, agent: true,
                council: options.0, computer: options.1, media: options.2))
        }
        var details = binding.description
        details.adapterVersions?["mlx"] = "another-version"
        let config = try XCTUnwrap(JSONSerialization.jsonObject(with:
            Data(contentsOf: model.sourceURL.appendingPathComponent("config.json"))) as? [String: Any])
        XCTAssertNil(ExternalAgentProtocol.capability(config: config, directory: model.sourceURL,
            layout: binding.layout, description: details))
        details = binding.description; details.environmentFingerprint = nil
        XCTAssertNil(ExternalAgentProtocol.capability(config: config, directory: model.sourceURL,
            layout: binding.layout, description: details))
        try Data("changed template".utf8).write(to: model.sourceURL.appendingPathComponent("chat_template.jinja"))
        XCTAssertNil(ExternalAgentProtocol.capability(config: config, directory: model.sourceURL,
            layout: binding.layout, description: binding.description))
        let old = ExternalModelAdapters.Manifest(apiVersion: 1, id: adapter.manifest.id,
            version: "1.0", name: "Old Chat adapter", matches: adapter.manifest.matches,
            dependencies: adapter.manifest.dependencies)
        try JSONEncoder().encode(old).write(to: adapter.directory.appendingPathComponent("manifest.json"))
        let oldAdapter = try ExternalModelAdapters.read(adapter.directory)
        details = binding.description; details.adapterDigest = oldAdapter.digest
        var legacy = model
        legacy.externalEngine = try XCTUnwrap(ExternalMLXEngine.chatBinding(for: model,
            layout: oldAdapter.layout, description: details))
        XCTAssertNil(legacy.externalEngine?.agent)
        XCTAssertEqual(ModelUsagePresentation(model: legacy).modes, [.chat])
        XCTAssertNoThrow(try ExternalAgentProtocol.validate(model: legacy, agent: false))
        XCTAssertThrowsError(try ExternalAgentProtocol.validate(model: legacy, agent: true))
    }

    func testAdapterRollbackInvalidatesLoadedAgentBindingWithoutChangingItsFiles() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let (model, _) = try agentFixture(root)
        let original = try XCTUnwrap(model.externalEngine)
        let selectedRoot = root.appendingPathComponent("registry/test-loader")
        let directory = selectedRoot.appendingPathComponent("versions/current")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        for file in ExternalModelAdapters.files {
            try FileManager.default.copyItem(at: original.layout.adapter!.directory.appendingPathComponent(file),
                to: directory.appendingPathComponent(file))
        }
        let package = try ExternalModelAdapters.read(directory)
        let selected = ExternalMLXEngine.ChatBinding(layout: package.layout, description: original.description,
            packageFingerprint: original.packageFingerprint, customCodeFile: original.customCodeFile,
            confirmed: true, agent: original.agent)
        let active = selectedRoot.appendingPathComponent("active.json")
        try JSONEncoder().encode(ExternalModelAdapters.Selection(current: "current", previous: "old")).write(to: active)
        XCTAssertNoThrow(try selected.validateSelection())
        try JSONEncoder().encode(ExternalModelAdapters.Selection(current: "old", previous: "current")).write(to: active)
        XCTAssertThrowsError(try selected.validateSelection())
        XCTAssertNoThrow(try package.revalidate())
    }

    @MainActor
    func testExternalAdmissionRequiresExactPackageConfirmationAndRejectsChangedCode() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            let fixture = try chatFixture(root)
            var model = fixture.0
            let inspection = fixture.1
            let engine = LLMEngine(packageProbe: { _ in inspection })
            XCTAssertFalse(model.isLoadable)
            XCTAssertFalse(model.canLoadInChat)
            let denied = await engine.load(model, from: model.sourceURL)
            XCTAssertFalse(denied)
            model.externalEngine?.confirmed = true
            XCTAssertTrue(model.canLoadInChat)
            try Data("# replaced code\n".utf8).write(to: model.sourceURL.appendingPathComponent("model.py"))
            let stale = await engine.load(model, from: model.sourceURL)
            XCTAssertFalse(stale)
            XCTAssertFalse(engine.isModelLoaded)
            await engine.unload()
            XCTAssertTrue(engine.isModelLifecycleFullyReleased)
        }
    }

    @MainActor
    func testExternalLifecycleStreamsHistoryAndJoinsOnUnload() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            let fixture = try chatFixture(root, behavior: "stderr")
            var model = fixture.0
            let inspection = fixture.1
            model.externalEngine?.confirmed = true
            let engine = LLMEngine(packageProbe: { _ in inspection })
            let loaded = await engine.load(model, from: model.sourceURL)
            XCTAssertTrue(loaded, engine.errorMessage ?? "")
            XCTAssertTrue(engine.isModelLoaded)
            XCTAssertTrue(engine.isExternalMLXLoaded)
            XCTAssertNotNil(engine.loadedModelContinuityFingerprint)
            XCTAssertGreaterThan(engine.externalProcessMemoryBytes, 0)
            let store = try ChatStore(unavailableReason: "External chat fixture")
            let thread = try store.createThread(mode: .temporary)
            let messages = [["role": "user", "content": "remember plum"],
                            ["role": "assistant", "content": "plum"], ["role": "user", "content": "repeat"]]
            let (count, stream) = try await engine.externalChatStream(messages: messages,
                parameters: engine.parameters(for: thread.runtimeDescriptor), thinkingEnabled: false,
                reasoningStrength: .none, chat: thread.runtimeDescriptor.identity)
            XCTAssertEqual(count, 10)
            var text = ""
            for try await event in stream { if case .chunk(let chunk) = event { text += chunk } }
            XCTAssertEqual(text, "remember plum|plum|repeat")
            await engine.generationFinished()
            XCTAssertEqual(engine.phase, .ready)
            await engine.unload()
            XCTAssertTrue(engine.isModelLifecycleFullyReleased)
            XCTAssertEqual(engine.externalProcessMemoryBytes, 0)
        }
    }

    @MainActor
    func testAutomaticSamplingSummaryMatchesExternalWorkerRequest() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            let (original, inspection) = try chatFixture(root, recordsGeneration: true)
            try "# Recommended Sampling Parameters\ntemperature=0.85 top_p=0.95 top_k=20 min_p=0 presence_penalty=1.1 repetition_penalty=1.0"
                .write(to: inspection.canonicalURL.appendingPathComponent("README.md"), atomically: true, encoding: .utf8)
            let prepared = try await ModelSamplingMetadata.load(at: inspection.canonicalURL,
                format: inspection.format, architecture: inspection.architecture)
            let updatedInspection = ModelPackageInspection(canonicalURL: inspection.canonicalURL, format: inspection.format,
                architecture: inspection.architecture, quantizationLabel: inspection.quantizationLabel,
                kind: inspection.kind, capabilities: inspection.capabilities, weightLayout: inspection.weightLayout,
                ggufHeader: inspection.ggufHeader, sizeBytes: inspection.sizeBytes,
                incompatibilities: inspection.incompatibilities, preOpensThinking: inspection.preOpensThinking,
                directEntryCount: inspection.directEntryCount, isModelPackage: inspection.isModelPackage, samplingMetadata: prepared)
            var model = DiscoveredModel(inspection: updatedInspection)
            let originalBinding = try XCTUnwrap(original.externalEngine)
            model.externalEngine = try XCTUnwrap(ExternalMLXEngine.chatBinding(for: model,
                layout: originalBinding.layout, description: originalBinding.description))
            model.externalEngine?.confirmed = true
            let engine = LLMEngine(packageProbe: { _ in updatedInspection })
            let loaded = await engine.load(model, from: model.sourceURL)
            XCTAssertTrue(loaded, engine.errorMessage ?? "")
            let store = try ChatStore(unavailableReason: "Sampling request fixture")
            let thread = try store.createThread(mode: .temporary)
            let settings = ChatGenerationSettings(thread: thread, model: model)
            let parameters = GenerationPolicy.parameters(for: settings)
            let (_, stream) = try await engine.externalChatStream(messages: [["role": "user", "content": "fixture"]],
                parameters: parameters, thinkingEnabled: false, reasoningStrength: .none,
                chat: thread.runtimeDescriptor.identity)
            for try await _ in stream { }
            await engine.generationFinished()
            let bytes = try Data(contentsOf: root.appendingPathComponent("generation-requests.jsonl"))
            let request = try XCTUnwrap(JSONSerialization.jsonObject(with: bytes) as? [String: Any])
            let sampling = try XCTUnwrap(request["sampling"] as? [String: NSNumber])
            for (key, value) in [("temperature", 0.85), ("top_p", 0.95), ("top_k", 20.0),
                ("min_p", 0.0), ("repetition_penalty", 1.0), ("presence_penalty", 1.1)] {
                XCTAssertEqual(try XCTUnwrap(sampling[key]).doubleValue, value, accuracy: 0.000001, key)
            }
            XCTAssertTrue(model.automaticSampling(agent: false, thinking: true).summary.contains("temperature 0.85"))
            await engine.unload()
        }
    }

    @MainActor
    func testExternalErrorsReachChatInsteadOfSuccessfulEmptyAnswer() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            let fixture = try chatFixture(root, behavior: "failure")
            var model = fixture.0
            let inspection = fixture.1
            model.externalEngine?.confirmed = true
            let engine = LLMEngine(packageProbe: { _ in inspection })
            let loaded = await engine.load(model, from: model.sourceURL)
            XCTAssertTrue(loaded, engine.errorMessage ?? "")
            let store = try ChatStore(unavailableReason: "External chat fixture")
            let thread = try store.createThread(mode: .temporary)
            do {
                let (_, stream) = try await engine.externalChatStream(messages: [["role": "user", "content": "fail"]],
                    parameters: engine.parameters(for: thread.runtimeDescriptor), thinkingEnabled: false,
                    reasoningStrength: .none, chat: thread.runtimeDescriptor.identity)
                for try await _ in stream { }
                XCTFail("Worker failure must throw")
            } catch {
                XCTAssertTrue(error.localizedDescription.contains("fixture_failure"), error.localizedDescription)
            }
            await engine.generationFinished()
            await engine.unload()
            XCTAssertTrue(engine.isModelLifecycleFullyReleased)
        }
    }

    @MainActor
    func testExternalCancelledLoadWaitsForChildExit() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            let fixture = try chatFixture(root, behavior: "load_wait")
            var model = fixture.0
            let inspection = fixture.1
            model.externalEngine?.confirmed = true
            let engine = LLMEngine(packageProbe: { _ in inspection })
            let load = Task { await engine.load(model, from: model.sourceURL) }
            for _ in 0..<200 {
                if engine.phase == .loading { break }
                try await Task.sleep(for: .milliseconds(10))
            }
            try await Task.sleep(for: .milliseconds(150))
            load.cancel()
            let result = await load.value
            XCTAssertFalse(result)
            await engine.unload()
            XCTAssertTrue(engine.isModelLifecycleFullyReleased)
        }
    }

    @MainActor
    func testExternalStopBoundsAnUnresponsiveGenerationAndAllowsUnload() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            let fixture = try chatFixture(root, behavior: "wait")
            var model = fixture.0
            let inspection = fixture.1
            model.externalEngine?.confirmed = true
            let engine = LLMEngine(packageProbe: { _ in inspection })
            let loaded = await engine.load(model, from: model.sourceURL)
            XCTAssertTrue(loaded, engine.errorMessage ?? "")
            let store = try ChatStore(unavailableReason: "External chat fixture")
            let thread = try store.createThread(mode: .temporary)
            let (_, stream) = try await engine.externalChatStream(messages: [["role": "user", "content": "wait"]],
                parameters: engine.parameters(for: thread.runtimeDescriptor), thinkingEnabled: false,
                reasoningStrength: .none, chat: thread.runtimeDescriptor.identity)
            let consumer = Task { for try await _ in stream { } }
            try await Task.sleep(for: .milliseconds(100))
            let started = ContinuousClock.now
            consumer.cancel()
            await engine.generationFinished()
            _ = await consumer.result
            XCTAssertLessThan(started.duration(to: .now), .seconds(6))
            await engine.unload()
            XCTAssertTrue(engine.isModelLifecycleFullyReleased)
        }
    }

    /// a count that waits behind the worker is abandoned, never the
    /// worker. Shutting it down unloaded Bonsai mid-task.
    @MainActor
    func testACancelledCountKeepsTheWorkerAndItsModel() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            let fixture = try chatFixture(root, behavior: "count_wait")
            var model = fixture.0
            let inspection = fixture.1
            model.externalEngine?.confirmed = true
            let engine = LLMEngine(packageProbe: { _ in inspection })
            let loaded = await engine.load(model, from: model.sourceURL)
            XCTAssertTrue(loaded, engine.errorMessage ?? "")
            let messages = [["role": "user", "content": "count me"]]
            let waiting = Task {
                try await engine.externalPromptTokenCount(messages: messages, thinkingEnabled: false, reasoningStrength: .none)
            }
            try await Task.sleep(for: .milliseconds(300))
            waiting.cancel()
            if case .success = await waiting.result { XCTFail("The cancelled count must not return") }
            XCTAssertTrue(engine.isExternalMLXLoaded)
            let count = try await engine.externalPromptTokenCount(messages: messages, thinkingEnabled: false,
                                                                  reasoningStrength: .none)
            XCTAssertEqual(count, 10)
            await engine.unload()
            XCTAssertTrue(engine.isModelLifecycleFullyReleased)
        }
    }

    func testExternalMemoryAdmissionIncludesSystemUsageAndHeadroom() throws {
        let gb: UInt64 = 1024 * 1024 * 1024
        XCTAssertNoThrow(try ExternalMLXEngine.validateMemoryAdmission(weightBytes: Int64(10 * gb),
            physicalBytes: 32 * gb, usedBytes: 8 * gb))
        XCTAssertThrowsError(try ExternalMLXEngine.validateMemoryAdmission(weightBytes: Int64(20 * gb),
            physicalBytes: 32 * gb, usedBytes: 20 * gb))
    }

    @MainActor
    func testExternalSaved64KReloadAndExactPassGrowthBeforeGeneration() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            let fixture = try chatFixture(root, contextWindow: 262_144, promptTokens: 50_000,
                                          recordsGeneration: true)
            var model = fixture.0
            model.externalEngine?.confirmed = true
            let defaults = UserDefaults.standard
            let previousArguments = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
            var arguments = previousArguments
            var chosen = defaults.dictionary(forKey: ModelLoadMemory.contextKey) ?? [:]
            chosen[model.id] = 65_536
            arguments[ModelLoadMemory.contextKey] = chosen
            defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)
            defer { defaults.setVolatileDomain(previousArguments, forName: UserDefaults.argumentDomain) }
            let inspection = fixture.1
            let engine = LLMEngine(packageProbe: { _ in inspection })
            let store = try ChatStore(unavailableReason: "External context transport fixture")
            let thread = try store.createThread(mode: .temporary)
            var parameters = engine.parameters(for: thread.runtimeDescriptor)
            parameters.maxTokens = 8192
            let physical = 64 * ModelLoadMemory.gib
            let reserve = ModelMemoryPolicy.current().reserve(physicalBytes: physical)
            let promptCache = try XCTUnwrap(ModelLoadMemory.estimate(model: model, context: 50_000).kv)
            let workingTokens = 50_000 + ModelLoadMemory.passWorkingReserveTokens
            let exactCache = try XCTUnwrap(ModelLoadMemory.estimate(model: model, context: workingTokens).kv)
            let calls = root.appendingPathComponent("generation-requests.jsonl")
            // Both initial load and reload use the same host observation as the
            // exact-fitting pass below, independently of other apps on this Mac.
            engine.loadMemoryForTesting = (physical, physical - reserve - exactCache - ModelLoadMemory.gib)
            do {
                let loaded = await engine.load(model, from: model.sourceURL)
                XCTAssertTrue(loaded, engine.errorMessage ?? "")
                XCTAssertFalse(engine.loadedWithMemoryOvercommit)
                XCTAssertEqual(engine.effectiveContextTokens, 65_536)
                var overflowing = parameters
                overflowing.maxTokens = Int.max
                do {
                    _ = try await engine.externalChatStream(messages: [["role": "user", "content": "large prompt"]],
                        parameters: overflowing, thinkingEnabled: false, reasoningStrength: .none,
                        chat: thread.runtimeDescriptor.identity)
                    XCTFail("Prompt plus output overflow must fail closed")
                } catch ChatContentLimitError.contextWindowExceeded(let required, let limit) {
                    XCTAssertEqual(required, Int.max)
                    XCTAssertEqual(limit, 65_536)
                }
                XCTAssertFalse(FileManager.default.fileExists(atPath: calls.path))
                // Only the prompt fits. The shared working reserve must refuse
                // before the fake process receives any generation request; it is
                // independent of the unchanged 8K requested output sent below.
                engine.externalPassMemoryForTesting = (physical, physical - reserve - promptCache - ModelLoadMemory.gib)
                do {
                    _ = try await engine.externalChatStream(messages: [["role": "user", "content": "large prompt"]],
                        parameters: parameters, thinkingEnabled: false, reasoningStrength: .none,
                        chat: thread.runtimeDescriptor.identity)
                    XCTFail("Output cache growth must be admitted before generation")
                } catch ChatContentLimitError.contextMemoryShortage(let tokens, let needed, let available) {
                    XCTAssertEqual(tokens, workingTokens)
                    XCTAssertEqual(needed, exactCache + ModelLoadMemory.gib)
                    XCTAssertEqual(available, promptCache + ModelLoadMemory.gib)
                }
                XCTAssertFalse(FileManager.default.fileExists(atPath: calls.path))
                XCTAssertEqual(engine.phase, .ready)
                // Exact equality fits; the original 64K choice reaches the worker.
                engine.externalPassMemoryForTesting = (physical, physical - reserve - exactCache - ModelLoadMemory.gib)
                let (count, stream) = try await engine.externalChatStream(messages: [["role": "user", "content": "large prompt"]],
                    parameters: parameters, thinkingEnabled: false, reasoningStrength: .none,
                    chat: thread.runtimeDescriptor.identity)
                XCTAssertEqual(count, 50_000)
                for try await _ in stream { }
                await engine.generationFinished()
                let lines = try String(contentsOf: calls, encoding: .utf8).split(separator: "\n")
                XCTAssertEqual(lines.count, 1)
                let request = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(try XCTUnwrap(lines.first).utf8)) as? [String: Any])
                XCTAssertEqual(request["context_limit"] as? Int, 65_536)
                XCTAssertEqual(request["max_tokens"] as? Int, 8192)
                await engine.unload()
                let reloaded = await engine.load(model, from: model.sourceURL)
                XCTAssertTrue(reloaded, engine.errorMessage ?? "")
                XCTAssertFalse(engine.loadedWithMemoryOvercommit)
                XCTAssertEqual(engine.effectiveContextTokens, 65_536)
                await engine.unload()
            } catch {
                await engine.unload()
                throw error
            }
            XCTAssertTrue(engine.isModelLifecycleFullyReleased)
        }
    }

    @MainActor
    func testFreshLoadHeadroomUsesEachObservationWithoutReducingReserve() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = try chatFixture(root, contextWindow: 262_144, promptTokens: 50_000).0
        let physical = 64 * ModelLoadMemory.gib
        let estimate = ModelLoadMemory.estimate(model: model, context: 32_768)
        let request = ModelLoadMemory.Request(modelName: model.name, estimate: estimate,
            policy: .balanced, physical: physical, used: 0)
        let plan = ModelLoadMemory.LoadPlan(context: 65_536, policy: .balanced,
            overcommit: false, admitted: 32_768)
        XCTAssertGreaterThan(request.reserve, 0)
        XCTAssertLessThan(request.required, physical)
        let fittingUse = physical - request.required
        XCTAssertNoThrow(try plan.validateFreshHeadroom(model: model, physical: physical, used: fittingUse))
        XCTAssertThrowsError(try plan.validateFreshHeadroom(model: model, physical: physical, used: fittingUse + 1))
        XCTAssertThrowsError(try plan.validateFreshHeadroom(model: model, physical: physical, used: nil))
        XCTAssertEqual(plan.context, 65_536)
        XCTAssertEqual(plan.admitted, 32_768)
        XCTAssertFalse(plan.overcommit)
    }

    /// follow-up: only full-attention layers grow with the context.
    func testMemoryEstimateCountsOnlyGrowingCachesAndScalesDefaultContextWithTheMac() throws {
        let gib = ModelLoadMemory.gib
        // Qwen3.5-style hybrid (Agents-A1-4B): one full layer in four.
        let hybrid: [String: Any] = ["num_hidden_layers": 32, "num_attention_heads": 16,
            "num_key_value_heads": 4, "head_dim": 256, "dtype": "bfloat16",
            "layer_types": (0..<32).map { $0 % 4 == 3 ? "full_attention" : "linear_attention" }]
        let hybridLayout = try XCTUnwrap(ModelLoadMemory.kvLayout(config: hybrid))
        let everyLayer = try XCTUnwrap(ModelLoadMemory.kvBytesPerToken(config: hybrid))
        XCTAssertEqual(hybridLayout.perToken, everyLayer / 4)
        XCTAssertEqual(hybridLayout.fixed, 24 * 8 * 1_048_576)
        // Gemma-style: five sliding-window layers per full layer.
        let sliding: [String: Any] = ["text_config": ["num_hidden_layers": 48, "num_attention_heads": 16,
            "num_key_value_heads": 8, "head_dim": 256, "dtype": "bfloat16", "sliding_window": 1024,
            "layer_types": (0..<48).map { $0 % 6 == 5 ? "full_attention" : "sliding_attention" }]]
        let slidingLayout = try XCTUnwrap(ModelLoadMemory.kvLayout(config: sliding))
        let perLayer = try XCTUnwrap(ModelLoadMemory.kvBytesPerToken(config: sliding)) / 48
        XCTAssertEqual(slidingLayout.perToken, perLayer * 8)
        XCTAssertEqual(slidingLayout.fixed, perLayer * 40 * 1024)
        // A plain config keeps counting every layer.
        let dense: [String: Any] = ["num_hidden_layers": 48, "num_attention_heads": 32,
            "num_key_value_heads": 8, "head_dim": 128, "dtype": "bfloat16"]
        XCTAssertEqual(ModelLoadMemory.kvLayout(config: dense)?.perToken, ModelLoadMemory.kvBytesPerToken(config: dense))
        XCTAssertEqual(ModelLoadMemory.kvLayout(config: dense)?.fixed, 0)

        let small = ModelLoadMemory.Estimate(weights: 9 * gib, kvPerToken: hybridLayout.perToken,
            kvFixed: hybridLayout.fixed, overhead: gib, context: 32_768)
        XCTAssertEqual(ModelLoadMemory.defaultContext(base: small, upper: 262_144, physical: 32 * gib), 262_144)
        let large = ModelLoadMemory.Estimate(weights: 20 * gib, kvPerToken: 80 * 1024, overhead: gib, context: 32_768)
        XCTAssertEqual(ModelLoadMemory.defaultContext(base: large, upper: 262_144, physical: 32 * gib), 32_768,
                       "Never below the previous 32k default")
        XCTAssertEqual(ModelLoadMemory.defaultContext(base: large, upper: 262_144, physical: 256 * gib), 262_144)
        XCTAssertEqual(ModelLoadMemory.defaultContext(base: large, upper: 8_192, physical: 256 * gib), 8_192)
        XCTAssertEqual(ContextMeterPresentation.compact(32_768), "32K")
        XCTAssertEqual(ContextMeterPresentation.compact(262_144), "256K")
        XCTAssertEqual(ContextMeterPresentation.compact(12_400), "12.4K")
    }

    @MainActor
    func testMLXAdmitsItsWorkingContextAndKeepsTheChosenWindow() async throws {
        let gib = ModelLoadMemory.gib
        let root = TestFixtureDirectory.root.appendingPathComponent("LazyWindow-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let config: [String: Any] = ["num_hidden_layers": 32, "num_attention_heads": 16,
            "num_key_value_heads": 4, "head_dim": 256, "dtype": "bfloat16",
            "layer_types": (0..<32).map { $0 % 4 == 3 ? "full_attention" : "linear_attention" }]
        try JSONSerialization.data(withJSONObject: config).write(to: root.appendingPathComponent("config.json"))
        func model(_ format: ModelPackageFormat) -> DiscoveredModel {
            DiscoveredModel(name: "window-fixture", inspection: .init(
                canonicalURL: root, format: format, architecture: "qwen3_5", kind: .llm,
                capabilities: ModelCapabilities(contextWindow: 262_144),
                weightLayout: .single("model.safetensors"), ggufHeader: nil, sizeBytes: Int64(8 * gib),
                incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        }
        let mlx = model(.mlxSafetensors)
        let fitted = ModelLoadMemory.fittedLoad(model: mlx, policy: .balanced, physical: 32 * gib, used: 12 * gib)
        XCTAssertEqual(fitted.request.estimate.context, ModelLoadMemory.admittedWorkingContext)
        XCTAssertEqual(fitted.window, 262_144)
        XCTAssertFalse(fitted.request.needsConfirmation, "The whole 256K cache is not needed at load")

        let plan = try await ModelLoadMemory.plan(model: mlx, confirmation: nil, physical: 32 * gib, used: 12 * gib)
        XCTAssertEqual(plan.context, 262_144)
        XCTAssertEqual(plan.admitted, ModelLoadMemory.admittedWorkingContext)
        XCTAssertFalse(plan.overcommit)
        let anyway = try await ModelLoadMemory.plan(model: mlx, confirmation: { _ in .loadAnyway },
                                                    physical: 32 * gib, used: 30 * gib)
        XCTAssertEqual(anyway.context, 262_144, "Load anyway keeps the chosen window")
        XCTAssertEqual(anyway.admitted, ModelLoadMemory.admittedWorkingContext)
        XCTAssertTrue(anyway.overcommit)

        // Native next-step growth is checked after the execution cache is
        // selected; load admission is neither a resident cache nor a credit.
        XCTAssertEqual(ModelLoadMemory.nativeAttentionHeadCount(model: mlx), 16)

        // llama.cpp allocates its whole context at load: GGUF admits the window.
        let gguf = ModelLoadMemory.fittedLoad(model: model(.gguf), policy: .balanced, physical: 32 * gib, used: 12 * gib)
        XCTAssertEqual(gguf.window, gguf.request.estimate.context)

        XCTAssertEqual(ModelLoadMemory.usedExcluding(replacedWeights: .max), 0)
    }

    func testMemoryEstimateUsesKVGeometryContextAndBinaryUnits() throws {
        let config: [String: Any] = ["num_hidden_layers": 48, "num_attention_heads": 32,
            "num_key_value_heads": 8, "head_dim": 128, "dtype": "bfloat16"]
        let rate = try XCTUnwrap(ModelLoadMemory.kvBytesPerToken(config: config))
        XCTAssertEqual(rate, 196608)
        let estimate = ModelLoadMemory.Estimate(weights: 21_072_747_354,
            kvPerToken: rate, overhead: ModelLoadMemory.gib, context: 32768)
        XCTAssertEqual(estimate.kv, 6 * ModelLoadMemory.gib)
        XCTAssertEqual(estimate.atContext(4096).kv, 805_306_368)
        XCTAssertTrue(estimate.summary.contains("GB"))
        XCTAssertNil(ModelLoadMemory.kvBytesPerToken(config: ["num_hidden_layers": true]))
        XCTAssertNil(ModelLoadMemory.kvBytesPerToken(config: ["num_hidden_layers": -1]))
        XCTAssertEqual(ModelLoadMemory.add(.max, 1), .max)
        XCTAssertEqual(ModelLoadMemory.multiply(.max, 2), .max)
    }

    func testMemoryCalibrationDoesNotExtrapolateOrMatchChangedBindings() throws {
        let gib = ModelLoadMemory.gib
        let package = String(repeating: "a", count: 64), environment = String(repeating: "b", count: 64)
        let template = String(repeating: "c", count: 64)
        let observation = ModelLoadMemory.Calibration(version: 1, packageFingerprint: package,
            environmentFingerprint: environment, templateSHA256: template, physicalBytes: 32 * gib,
            completedContextTokens: 3780, completedPeakBytes: 23_266_885_544,
            attemptedContextTokens: 8192, attemptedPeakLowerBoundBytes: 24_182_603_688,
            requestedContextTokens: 32768, reserveBytes: 3_435_973_836,
            sourceEvidenceSHA256: String(repeating: "d", count: 64))
        let estimate = ModelLoadMemory.Estimate(weights: 21_072_747_354, kvPerToken: 196608,
            overhead: gib, context: 3780, calibration: observation)
        XCTAssertEqual(estimate.total, observation.completedPeakBytes)
        XCTAssertGreaterThan(estimate.overhead, gib)
        XCTAssertEqual(estimate.atContext(8192).overhead, gib)
        XCTAssertEqual(estimate.atContext(32768).overhead, gib, "A small-context calibration must not become a 32k measurement")
        let request = ModelLoadMemory.Request(modelName: "fixture", estimate: estimate.atContext(32768),
            policy: .off, physical: 32 * gib, used: 0)
        XCTAssertTrue(request.needsConfirmation, "Unverified larger contexts still need an explicit choice")
        XCTAssertEqual(request.smallerContext, 3780)
        var limitedObservation = observation
        limitedObservation.loadAnywayContextTokens = 8192
        let limited = ModelLoadMemory.Estimate(weights: estimate.weights, kvPerToken: estimate.kvPerToken,
            overhead: gib, context: 32768, calibration: limitedObservation)
        XCTAssertEqual(ModelLoadMemory.Request(modelName: "fixture", estimate: limited,
            policy: .off, physical: 32 * gib, used: 0).smallerContext, 3780)
        let limitedRequest = ModelLoadMemory.Request(modelName: "fixture", estimate: limited.atContext(8192),
            policy: .off, physical: 32 * gib, used: 0)
        XCTAssertTrue(limitedRequest.needsConfirmation, "An unverified 8k context still requires Load anyway")
        XCTAssertEqual(limitedRequest.smallerContext, 3780, "Offer the measured context that needs no second confirmation")
        XCTAssertEqual(limited.atContext(8192).overhead, gib, "The measured 3780-token peak is not an 8k measurement")
        let lowHeadroom = ModelLoadMemory.Request(modelName: "fixture", estimate: estimate,
            policy: .balanced, physical: 32 * gib, used: 16 * gib)
        XCTAssertTrue(lowHeadroom.needsConfirmation, "A measured context does not bypass current headroom")
        var model = DiscoveredModel(name: "calibration-fixture", inspection: .init(
            canonicalURL: URL(fileURLWithPath: "/fixture/calibration"), format: .mlxSafetensors,
            architecture: "custom", kind: .llm, capabilities: .unknown,
            weightLayout: .single("model.safetensors"), ggufHeader: nil, sizeBytes: 21_072_747_354,
            incompatibilities: [.requiresCustomModelCode("model.py")], preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true))
        func binding(packageID: String = package, environmentID: String = environment,
                     templateID: String = template, contentID: String? = nil) -> ExternalMLXEngine.ChatBinding {
            .init(layout: .init(root: URL(fileURLWithPath: "/fixture/engine")),
                description: .init(executable: "python", python: "3", mlx: "1", mlxLM: "2", architectures: [],
                    environmentFingerprint: environmentID, runtimeContentFingerprint: contentID),
                packageFingerprint: packageID, customCodeFile: "model.py",
                agent: .init(dialect: .ifmJSON, templateSHA256: templateID))
        }
        model.externalEngine = binding()
        XCTAssertEqual(ModelLoadMemory.calibration(model: model, physical: 32 * gib, records: [observation]), observation)
        XCTAssertNil(ModelLoadMemory.calibration(model: model, physical: 64 * gib, records: [observation]))
        XCTAssertNil(ModelLoadMemory.calibration(model: model, physical: 32 * gib, records: [observation, observation]))
        for changed in [binding(packageID: environment), binding(environmentID: package), binding(templateID: package)] {
            model.externalEngine = changed
            XCTAssertNil(ModelLoadMemory.calibration(model: model, physical: 32 * gib, records: [observation]))
        }
        var portable = observation
        let content = String(repeating: "e", count: 64)
        portable.runtimeContentFingerprint = content
        model.externalEngine = binding(environmentID: package, contentID: content)
        XCTAssertEqual(ModelLoadMemory.calibration(model: model, physical: 32 * gib, records: [portable]), portable)
        XCTAssertNotEqual(model.externalEngine?.consentKey, binding(contentID: content).consentKey,
            "Equivalent runtime code at another install path must not inherit code consent")
        for changed in [binding(contentID: package), binding(), binding(packageID: environment, contentID: content),
                        binding(templateID: package, contentID: content)] {
            model.externalEngine = changed
            XCTAssertNil(ModelLoadMemory.calibration(model: model, physical: 32 * gib, records: [portable]))
        }
    }

    func testMemoryPoliciesNeverSilentlyOvercommitAndSeparatePhysicalLimit() {
        let gib = ModelLoadMemory.gib
        XCTAssertEqual(ModelMemoryPolicy.balanced.reserve(physicalBytes: 32 * gib), 3_435_973_836)
        let estimate = ModelLoadMemory.Estimate(weights: 20 * gib, kvPerToken: 1024 * 1024,
                                               overhead: gib, context: 8192)
        for policy in ModelMemoryPolicy.allCases {
            let request = ModelLoadMemory.Request(modelName: "fixture", estimate: estimate,
                policy: policy, physical: 32 * gib, used: 16 * gib)
            XCTAssertTrue(request.needsConfirmation)
            XCTAssertNil(request.smallerContext)
        }
        let low = ModelLoadMemory.Request(modelName: "fixture", estimate: estimate.atContext(4096),
            policy: .balanced, physical: 32 * gib, used: 8 * gib)
        XCTAssertEqual(low.smallerContext, nil) // weights + reserve leave < 2048 tokens
        let physical = ModelLoadMemory.Request(modelName: "fixture", estimate: estimate.atContext(32768),
            policy: .balanced, physical: 32 * gib, used: 0)
        XCTAssertTrue(physical.needsConfirmation)
        XCTAssertFalse(physical.exceedsPhysicalMemory, "The model still fits with a smaller context")
        XCTAssertFalse(physical.explanation.contains("Closing applications cannot"))
        let unknown = ModelLoadMemory.Request(modelName: "fixture", estimate: estimate,
            policy: .off, physical: 32 * gib, used: nil)
        XCTAssertTrue(unknown.needsConfirmation)
        let unknownCache = ModelLoadMemory.Request(modelName: "unknown-cache",
            estimate: .init(weights: 27 * gib, kvPerToken: nil, overhead: gib, context: 2048),
            policy: .balanced, physical: 32 * gib, used: 0)
        XCTAssertTrue(unknownCache.needsConfirmation)
        XCTAssertGreaterThan(unknownCache.required, unknownCache.physical)
        XCTAssertFalse(unknownCache.exceedsPhysicalMemory, "A provisional KV allowance is not a known physical limit")
    }

    func testLargeGGUFWindowsDoNotMakeFittingWeightsPhysicallyTooLarge() {
        let gib = ModelLoadMemory.gib
        let models: [(name: String, weights: UInt64, rate: UInt64, context: Int)] = [
            ("Xortron", 19_231_108_672, 65_536, 262_144),
            ("Gemma 4", 12_669_645_344, 344_064, 131_072)
        ]
        for model in models {
            let request = ModelLoadMemory.Request(modelName: model.name,
                estimate: .init(weights: model.weights, kvPerToken: model.rate, overhead: gib, context: model.context),
                policy: .balanced, physical: 32 * gib, used: 0)
            XCTAssertGreaterThan(request.required, request.physical, model.name)
            XCTAssertTrue(request.needsConfirmation, model.name)
            XCTAssertEqual(request.minimumRequired, model.weights + model.rate * 2048 + gib + request.reserve)
            XCTAssertFalse(request.exceedsPhysicalMemory, model.name)
            XCTAssertFalse(request.explanation.contains("Closing applications cannot"), model.name)
            let working = ModelLoadMemory.Request(modelName: model.name,
                estimate: request.estimate.atContext(32_768), policy: request.policy,
                physical: request.physical, used: 0)
            XCTAssertEqual(working.required, model.weights + model.rate * 32_768 + gib + request.reserve)
            XCTAssertFalse(working.exceedsPhysicalMemory, model.name)
            XCTAssertFalse(working.needsConfirmation, model.name)
        }
    }

    func testWeightsAbovePhysicalMemoryRemainTooLargeAtMinimumContext() {
        let gib = ModelLoadMemory.gib
        let request = ModelLoadMemory.Request(modelName: "40 GB",
            estimate: .init(weights: 40_000_000_000, kvPerToken: 65_536, overhead: gib, context: 32_768),
            policy: .balanced, physical: 32 * gib, used: 0)
        XCTAssertTrue(request.exceedsPhysicalMemory)
        XCTAssertTrue(request.needsConfirmation)
        XCTAssertGreaterThan(request.minimumRequired, request.physical)
        XCTAssertTrue(request.explanation.contains("Closing applications cannot"))
    }

    func testReplacingLoadedWeightsChangesAvailableMemoryWithoutChangingModelRequirement() {
        let gib = ModelLoadMemory.gib
        let estimate = ModelLoadMemory.Estimate(weights: 19_231_108_672, kvPerToken: 65_536,
                                               overhead: gib, context: 32_768)
        let occupied = ModelLoadMemory.Request(modelName: "Xortron", estimate: estimate,
            policy: .balanced, physical: 32 * gib, used: 16 * gib)
        let replacement = ModelLoadMemory.Request(modelName: "Xortron", estimate: estimate,
            policy: .balanced, physical: 32 * gib,
            used: ModelLoadMemory.usedExcluding(replacedWeights: 9_080_000_000, used: 16 * gib))
        XCTAssertTrue(occupied.needsConfirmation)
        XCTAssertFalse(occupied.exceedsPhysicalMemory)
        XCTAssertFalse(replacement.needsConfirmation)
        XCTAssertFalse(replacement.exceedsPhysicalMemory)
        XCTAssertEqual(occupied.required, replacement.required)
        XCTAssertEqual(replacement.used, 16 * gib - 9_080_000_000)
        XCTAssertEqual(ModelLoadMemory.usedExcluding(replacedWeights: .max, used: 16 * gib), 0)
        XCTAssertNil(ModelLoadMemory.usedExcluding(replacedWeights: 9_080_000_000, used: nil))
    }

    func testGGUFAutomaticContextFitsDownToTheAgentFloorAndPreservesAnExplicitWindow() throws {
        let gib = ModelLoadMemory.gib
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        var data = Data([0x47, 0x47, 0x55, 0x46])
        func integer<T: FixedWidthInteger>(_ value: T) {
            var littleEndian = value.littleEndian
            withUnsafeBytes(of: &littleEndian) { data.append(contentsOf: $0) }
        }
        func string(_ value: String) {
            integer(UInt64(value.utf8.count))
            data.append(contentsOf: value.utf8)
        }
        // Metadata only: the estimate reads geometry without loading a model.
        integer(UInt32(3)); integer(UInt64(0)); integer(UInt64(7))
        string("general.architecture"); integer(UInt32(8)); string("llama")
        for (key, value) in [("block_count", 32), ("context_length", 262_144),
                             ("attention.head_count", 8), ("attention.head_count_kv", 8),
                             ("attention.key_length", 256), ("attention.value_length", 256)] {
            string("llama.\(key)"); integer(UInt32(4)); integer(UInt32(value))
        }
        while data.count % 32 != 0 { data.append(0) }
        try data.write(to: root.appendingPathComponent("model.gguf"))
        let model = DiscoveredModel(name: "memory-fixture", inspection: .init(
            canonicalURL: root, format: .gguf, architecture: "llama", kind: .llm,
            capabilities: .init(contextWindow: 262_144), weightLayout: .gguf(["model.gguf"]),
            ggufHeader: nil, sizeBytes: Int64(20 * gib), incompatibilities: [], preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true))
        let defaults = MemoryOnlyTestDefaults()
        XCTAssertEqual(ModelLoadMemory.maximumContext(model: model), 131_072)
        let automatic = ModelLoadMemory.fittedLoad(model: model, policy: .balanced,
            physical: 32 * gib, used: 7 * gib, defaults: defaults)
        XCTAssertEqual(automatic.request.estimate.kvPerToken, 262_144)
        // A 2K window would fit here, but automatic fitting stops at 16K
        // because an Agent pass starts near 6K tokens; the load asks instead.
        XCTAssertEqual(automatic.window, ModelLoadMemory.automaticFitFloorTokens)
        XCTAssertTrue(automatic.request.needsConfirmation)
        XCTAssertFalse(automatic.request.exceedsPhysicalMemory)
        let larger = ModelLoadMemory.Request(modelName: model.name,
            estimate: automatic.request.estimate.atContext(4096), policy: .balanced,
            physical: 32 * gib, used: 7 * gib)
        XCTAssertTrue(larger.needsConfirmation)
        let largerMac = ModelLoadMemory.fittedLoad(model: model, policy: .balanced,
            physical: 64 * gib, used: 0, defaults: defaults)
        XCTAssertEqual(largerMac.window, 65_536)
        XCTAssertFalse(largerMac.request.needsConfirmation)
        let crowded = ModelLoadMemory.fittedLoad(model: model, policy: .balanced,
            physical: 32 * gib, used: 16 * gib, defaults: defaults)
        XCTAssertEqual(crowded.window, ModelLoadMemory.automaticFitFloorTokens)
        XCTAssertTrue(crowded.request.needsConfirmation)
        XCTAssertFalse(crowded.request.exceedsPhysicalMemory)

        defaults.register(defaults: [ModelLoadMemory.contextKey: [model.id: 262_144]])
        let chosen = ModelLoadMemory.fittedLoad(model: model, policy: .balanced,
            physical: 32 * gib, used: 7 * gib, defaults: defaults)
        XCTAssertEqual(chosen.window, 131_072)
        XCTAssertTrue(chosen.request.needsConfirmation)
        XCTAssertFalse(chosen.request.exceedsPhysicalMemory)
        XCTAssertFalse(chosen.request.explanation.contains("Closing applications cannot"))
    }

    func testSmallerContextIsOfferedOnlyWhenFullEstimateFits() {
        let gib = ModelLoadMemory.gib
        let request = ModelLoadMemory.Request(modelName: "fixture",
            estimate: .init(weights: 10 * gib, kvPerToken: 1024 * 1024, overhead: gib, context: 16384),
            policy: .balanced, physical: 32 * gib, used: 8 * gib)
        XCTAssertTrue(request.needsConfirmation)
        let smaller = request.smallerContext!
        XCTAssertEqual(smaller, 9216)
        let reduced = ModelLoadMemory.Request(modelName: "fixture", estimate: request.estimate.atContext(smaller),
            policy: request.policy, physical: request.physical, used: request.used)
        XCTAssertFalse(reduced.needsConfirmation)
    }

    func testSmallerContextIncludesFixedCachesInItsBudget() throws {
        let gib = ModelLoadMemory.gib
        let request = ModelLoadMemory.Request(modelName: "fixed-cache-fixture",
            estimate: .init(weights: 10 * gib, kvPerToken: 1024 * 1024, kvFixed: 3 * gib,
                            overhead: gib, context: 16384),
            policy: .balanced, physical: 32 * gib, used: 8 * gib)
        let smaller = try XCTUnwrap(request.smallerContext)
        XCTAssertEqual(smaller, 6144)
        let reduced = ModelLoadMemory.Request(modelName: request.modelName,
            estimate: request.estimate.atContext(smaller), policy: request.policy,
            physical: request.physical, used: request.used)
        XCTAssertFalse(reduced.needsConfirmation)
    }

    func testExternalMemoryRefusalReportsMeasuredK2DeficitWithoutReducingReserve() throws {
        let physical: UInt64 = 34_359_738_368
        let available: UInt64 = 19_398_180_864
        let admission = try ExternalMLXEngine.memoryAdmission(weightBytes: 21_072_747_354,
            physicalBytes: physical, usedBytes: physical - available)
        XCTAssertEqual(admission.reserveBytes, 3_435_973_836)
        XCTAssertEqual(admission.availableBytes, available)
        XCTAssertEqual(admission.missingBytes, 5_110_540_326)
        XCTAssertThrowsError(try ExternalMLXEngine.validateMemoryAdmission(weightBytes: 21_072_747_354,
            physicalBytes: physical, usedBytes: physical - available)) { error in
            guard case ExternalMLXEngine.SessionError.engine(let code, let detail) = error else {
                return XCTFail("Expected memory refusal, got \(error)")
            }
            XCTAssertEqual(code, "memory_budget")
            XCTAssertEqual(detail, admission.refusalDescription)
        }
        let usedAtBoundary = physical - admission.weightBytes - admission.reserveBytes
        XCTAssertNoThrow(try ExternalMLXEngine.validateMemoryAdmission(weightBytes: 21_072_747_354,
            physicalBytes: physical, usedBytes: usedAtBoundary))
        XCTAssertThrowsError(try ExternalMLXEngine.validateMemoryAdmission(weightBytes: 21_072_747_354,
            physicalBytes: physical, usedBytes: usedAtBoundary + 1))
    }

    func testExternalMemoryAdmissionFailsClosedForMissingOrInvalidMeasurements() throws {
        let gb: UInt64 = 1024 * 1024 * 1024
        for used: UInt64? in [nil, 32 * gb, 33 * gb] {
            XCTAssertThrowsError(try ExternalMLXEngine.validateMemoryAdmission(weightBytes: 1,
                physicalBytes: 32 * gb, usedBytes: used))
        }
        for weights: Int64 in [0, -1] {
            XCTAssertThrowsError(try ExternalMLXEngine.validateMemoryAdmission(weightBytes: weights,
                physicalBytes: 32 * gb, usedBytes: 0))
        }
        XCTAssertThrowsError(try ExternalMLXEngine.validateMemoryAdmission(weightBytes: 1,
            physicalBytes: gb, usedBytes: 0))
        XCTAssertNoThrow(try ExternalMLXEngine.validateMemoryAdmission(weightBytes: Int64.max,
            physicalBytes: UInt64.max, usedBytes: 0))
    }
}


extension ExternalMLXEngineTests {
    @MainActor
    func testOrdinaryChatKeepsExternalHistoryAndRejectsAgentWithoutCreatingTurn() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            let fixture = try chatFixture(root)
            var model = fixture.0
            let inspection = fixture.1
            model.externalEngine?.confirmed = true
            let store = try ChatStore(unavailableReason: "External chat RAM fixture")
            let thread = try store.createThread(mode: .temporary)
            thread.userMemoryEnabled = false
            thread.projectMemoryEnabled = false
            let engine = LLMEngine(packageProbe: { _ in inspection })
            let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
            runtime.chatAccess = store.persistence
            let controller = ChatController(persistence: store.persistence)
            try await runtime.load(model)
            for prompt in ["First plum", "Second cherry"] {
                XCTAssertTrue(controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime))
                for _ in 0..<600 {
                    if !controller.isGenerating { break }
                    try await Task.sleep(for: .milliseconds(10))
                }
                XCTAssertFalse(controller.isGenerating)
            }
            let answer = try XCTUnwrap(thread.sortedMessages.last)
            XCTAssertTrue(answer.content.contains("First plum"), answer.content)
            XCTAssertTrue(answer.content.contains("Second cherry"), answer.content)
            let count = thread.sortedMessages.count
            thread.agentMode = true
            XCTAssertFalse(controller.send(prompt: "must not run", images: [], videos: [], docs: [], thread: thread, runtime: runtime))
            XCTAssertEqual(thread.sortedMessages.count, count)
            XCTAssertEqual(controller.agentPersistenceWarning, ExternalAgentProtocol.Failure.unsupported.errorDescription)
            try await runtime.unload()
            XCTAssertTrue(engine.isModelLifecycleFullyReleased)
            try store.shutdown()
        }
    }

    @MainActor
    func testRealExternalModelUsesOrdinaryControllerHistory() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_EXTERNAL_CHAT_ACCEPTANCE"] == "1",
              let root = env["LLMINI_MLX_ENGINE_ROOT"],
              let package = env["LLMINI_MLX_ENGINE_CUSTOM_PACKAGE"] else {
            throw XCTSkip("Requires explicit external chat acceptance, engine and custom-code package")
        }
        let layout = ExternalMLXEngine.Layout(root: URL(fileURLWithPath: root))
        guard case .installed(let description) = await ExternalMLXEngine.status(of: layout) else { return XCTFail("No engine") }
        let inspection = try await ModelPackageProbe.probe(at: URL(fileURLWithPath: package))
        var model = DiscoveredModel(inspection: inspection)
        model.externalEngine = try XCTUnwrap(ExternalMLXEngine.chatBinding(for: model, layout: layout, description: description))
        model.externalEngine?.confirmed = true // explicit per-package acceptance opt-in
        let store = try ChatStore(unavailableReason: "External physical chat RAM fixture")
        let thread = try store.createThread(mode: .temporary)
        thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false
        thread.thinkingEnabled = false; thread.maxTokens = 512
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        runtime.chatAccess = store.persistence
        let controller = ChatController(persistence: store.persistence)
        try await runtime.load(model)
        XCTAssertTrue(engine.isExternalMLXLoaded)
        for prompt in ["Remember the word mango. Reply with that word only.", "Which word did I ask you to remember? Reply with that word only."] {
            XCTAssertTrue(controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime))
            for _ in 0..<1800 {
                if !controller.isGenerating { break }
                try await Task.sleep(for: .milliseconds(100))
            }
            XCTAssertFalse(controller.isGenerating)
            let content = try XCTUnwrap(thread.sortedMessages.last?.content)
            let parsed = ThinkingParser.parse(content)
            XCTAssertEqual(parsed.answer.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), "mango", content)
            XCTAssertFalse(content.contains("ifm|"), content)
        }
        XCTAssertGreaterThan(engine.peakExternalProcessMemoryBytes, 0)
        try await runtime.unload()
        XCTAssertTrue(engine.isModelLifecycleFullyReleased)
        try store.shutdown()
    }
}

extension ExternalMLXEngineTests {
    @MainActor
    func testExternalComposerExplainsUnsupportedModeBeforeLoadingAndKeepsDraft() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        var (model, _) = try chatFixture(root)
        model.externalEngine?.confirmed = true
        let draft = ComposerDraft()
        draft.text = "What can you do?"
        let snapshot = draft.snapshot
        do {
            _ = try await ComposerSubmissionCoordinator().submit(model: model,
                loadedModelIdentifier: { nil },
                load: { _ in XCTFail("Unsupported mode must fail before loading") },
                isCurrent: { true }, validateSelection: {
                    try ComposerModelCompatibilityPolicy.validate(model: model,
                        requiresTools: true, hasImages: false, hasVideos: false)
                }, send: { XCTFail("No turn may be created"); return false })
            XCTFail("Agent must be refused")
        } catch { XCTAssertEqual(error.localizedDescription, ExternalAgentProtocol.Failure.unsupported.errorDescription) }
        XCTAssertEqual(draft.snapshot, snapshot)
        XCTAssertNoThrow(try ComposerModelCompatibilityPolicy.validate(model: model,
            requiresTools: false, hasImages: false, hasVideos: false))
        XCTAssertThrowsError(try ComposerModelCompatibilityPolicy.validate(model: model,
            requiresTools: false, requiresCouncil: true, hasImages: false, hasVideos: false)) {
                XCTAssertEqual($0.localizedDescription, ExternalAgentProtocol.projectOnly)
            }
    }

    func testHarmonyWorkerHintRoutesImplicitHeadersAndPreopenedReasoningOnce() {
        for (suffix, raw) in [
            ("<|start|>assistant", "<|channel|>analysis<|message|>Private.<|end|><|start|>assistant<|channel|>final<|message|>Answer.<|return|>"),
            ("<|start|>assistant<|channel|>analysis<|message|>", "Private.<|end|><|start|>assistant<|channel|>final<|message|>Answer.<|return|>")
        ] {
            for offset in 0...raw.count {
                var stream = ExternalMLXEngine.OutputNormalizer()
                stream.prepare(protocol: "harmony-v1", renderedSuffix: suffix)
                let split = raw.index(raw.startIndex, offsetBy: offset)
                let content = stream.consume(String(raw[..<split])) + stream.consume(String(raw[split...])) + stream.finish()
                XCTAssertEqual(ThinkingParser.parse(content).thinking, "Private.")
                XCTAssertEqual(ThinkingParser.parse(content).answer, "Answer.")
                XCTAssertFalse(content.contains("<|"))
            }
        }
        var tool = ExternalMLXEngine.OutputNormalizer()
        tool.prepare(protocol: "harmony-v1", renderedSuffix: "<|start|>assistant")
        let raw = " to=functions.read_file<|channel|>commentary json<|message|>{\"path\":\"private.txt\"}<|call|>"
        var visible = ""
        for character in raw { visible += tool.consume(String(character)) }
        visible += tool.finish()
        XCTAssertEqual(visible, "")
    }

    func testIFMReasoningDelimitersRemainSeparateAtEveryChunkBoundary() {
        for name in ["think", "think_fast", "think_faster"] {
            let raw = "<ifm|\(name)>Private reasoning</ifm|\(name)>mango"
            for offset in 0...raw.count {
                var stream = ExternalMLXEngine.OutputNormalizer()
                let cut = raw.index(raw.startIndex, offsetBy: offset)
                let content = stream.consume(String(raw[..<cut]))
                    + stream.consume(String(raw[cut...])) + stream.finish()
                let parsed = ThinkingParser.parse(content)
                XCTAssertEqual(parsed.answer, "mango", "\(name): \(offset)")
                XCTAssertEqual(parsed.thinking, "Private reasoning", "\(name): \(offset)")
            }
        }
        // A rendered template may already open reasoning, and the model may
        // close another supported effort variant. Preserve the answer in both.
        var stream = ExternalMLXEngine.OutputNormalizer()
        let content = stream.consume("<think>Reasoning</ifm|think_fast>mango") + stream.finish()
        XCTAssertEqual(ThinkingParser.parse(content).answer, "mango")
    }

    func testIFMNormalizationPreservesOrdinaryTextAndSuppressesAnInterruptedDelimiter() {
        var stream = ExternalMLXEngine.OutputNormalizer()
        XCTAssertEqual(stream.consume("A value < 5; ordinary ifm|think text."), "A value < 5; ordinary ifm|think text.")
        XCTAssertEqual(stream.consume("Answer</ifm|thi"), "Answer")
        XCTAssertEqual(stream.finish(), "")
    }

    private struct ExternalCatalog: ModelCatalogScanning {
        let model: DiscoveredModel
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: [model]) }
    }

    @MainActor
    func testExternalPickerConfirmationRoutesOnlyTheExactPackageAndIsNotSavedAuthority() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let (model, _) = try chatFixture(root)
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false,
            scanner: ExternalCatalog(model: model), externalEngineLayout: .init(root: root))
        await library.scan()
        let store = try ChatStore(unavailableReason: "External routing RAM fixture")
        let thread = try store.createThread(mode: .temporary)
        let owners = try DualModelRuntimeOwners(store: store,
            appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas")),
            sharedMemoryStore: PersistentMemoryStore())
        let routing = ChatModelRouting(owners: owners, store: store)
        let pending = try XCTUnwrap(library.models.first)
        XCTAssertNotNil(pending.externalEngine)
        XCTAssertFalse(pending.canLoadInChat)
        XCTAssertThrowsError(try routing.select(pending, use: .single, for: thread))
        let confirmed = try library.confirmExternalCode(for: pending)
        try routing.select(confirmed, use: .single, for: thread)
        XCTAssertEqual(try routing.model(for: thread, library: library)?.id, confirmed.id)
        XCTAssertThrowsError(try routing.select(confirmed, use: .concurrentText, for: thread))
        let saved = try XCTUnwrap(thread.modelChoiceData)
        XCTAssertFalse(String(decoding: saved, as: UTF8.self).contains("confirmed"))
        XCTAssertFalse(String(decoding: saved, as: UTF8.self).contains("packageFingerprint"))
        let restarted = ModelLibrary(rootPaths: [], persistRootPaths: false,
            scanner: ExternalCatalog(model: model), externalEngineLayout: .init(root: root))
        await restarted.scan()
        XCTAssertThrowsError(try routing.model(for: thread, library: restarted))
        try await owners.shutdown()
        try store.shutdown()
    }
}

extension ExternalMLXEngineTests {
    func testOOMRecoveryUsesOnlyProvenOrdinaryAttentionAndDropsFailedWorkerCaches() async throws {
        let source = Data(ExternalMLXEngine.workerProgram.utf8).base64EncodedString()
        let script = """
            import ast, base64, sys, types, weakref
            nodes = [n for n in ast.parse(base64.b64decode('\(source)').decode()).body
                     if isinstance(n, ast.FunctionDef) and n.name in ('op_reset_session', 'op_recover_memory', 'prefill', 'op_unload')]
            core = types.ModuleType('mlx.core'); core.clear_cache = lambda: None
            mlx = types.ModuleType('mlx'); mlx.core = core
            sys.modules['mlx'] = mlx; sys.modules['mlx.core'] = core
            cache_module = types.ModuleType('mlx_lm.models.cache')
            class KVCache:
                state = [types.SimpleNamespace(shape=(1,1,128,32))] * 2
                def to_quantized(self, group_size=64, bits=8):
                    assert group_size == 32 and bits == 8
                    return Quantized()
            class Quantized:
                state = []
            class Recurrent: pass
            class Model: pass
            model = Model()
            caches = [KVCache()]
            cache_module.KVCache = KVCache
            cache_module.make_prompt_cache = lambda model: caches
            sys.modules['mlx_lm.models.cache'] = cache_module
            state = {'model': model, 'prompt_cache': Recurrent(), 'suspended_agent_cache': Recurrent()}
            refs = [weakref.ref(state['prompt_cache']), weakref.ref(state['suspended_agent_cache'])]
            observed = []
            state['model'] = lambda tokens, cache: observed.append(type(cache[0]).__name__)
            core.array = lambda tokens: types.SimpleNamespace(__getitem__=lambda self, index: tokens)
            class Tokens:
                def __getitem__(self, index): return self
            core.array = lambda tokens: Tokens()
            core.eval = lambda value: None
            ns = {'state': state, 'stop_requested': types.SimpleNamespace(is_set=lambda: False)}
            exec(compile(ast.Module(body=nodes, type_ignores=[]), '<recovery>', 'exec'), ns)
            result = ns['op_recover_memory']({'allow_automatic_8_bit': True})
            assert all(r() is None for r in refs)
            assert state['automatic_attention_kv8'] is True
            assert result['cache_note'].startswith('automatic attention KV8')
            options = {'kv_bits': 8, 'kv_group_size': 64, 'quantized_kv_start': 0}
            ns['prefill'](caches, list(range(256)), lambda count: None, options)
            assert observed == ['KVCache', 'Quantized'] and options['kv_group_size'] == 32
            observed.clear(); caches[:] = [KVCache()]
            ns['prefill'](caches, list(range(256)), lambda count: None)
            assert observed == ['KVCache', 'KVCache']
            class Unsupported(KVCache): pass
            caches[:] = [KVCache()]; caches[0].state = [types.SimpleNamespace(shape=(1,1,128,30))] * 2
            ns['prefill'](caches, [1], lambda count: None, options)
            assert 'automatic_attention_kv8' not in state and 'kv_bits' not in options
            state['model'] = model
            caches[:] = [KVCache()]
            caches.append(Recurrent())
            result = ns['op_recover_memory']({'allow_automatic_8_bit': True})
            assert 'automatic_attention_kv8' not in state
            assert result['cache_note'].startswith('automatic KV8 unavailable')
            caches[:] = [KVCache()]
            ns['op_recover_memory']({'allow_automatic_8_bit': False})
            assert 'automatic_attention_kv8' not in state
            state['automatic_attention_kv8'] = True
            ns['op_unload']({})
            assert 'automatic_attention_kv8' not in state
            print('worker OOM recovery preserves model, discards failed caches, and excludes recurrent state')
            """
        let result = await ExternalMLXEngine.runProcess(URL(fileURLWithPath: "/usr/bin/python3"), ["-c", script])
        switch result {
        case .success(let data): XCTAssertTrue(String(decoding: data, as: UTF8.self).contains("excludes recurrent state"))
        case .failure(let error): XCTFail("Isolated recovery failed: \(error)")
        }
        XCTAssertTrue(AgentMemoryFailure.isMetalOutOfMemory(ExternalMLXEngine.SessionError.engine(code: "metal_out_of_memory", detail: "device OOM")))
        XCTAssertFalse(AgentMemoryFailure.isRecoverable(ExternalMLXEngine.SessionError.engine(code: "ValueError", detail: "bad argument")))
    }
}

extension ExternalMLXEngineTests {
    func testWorkerPoolClearingUses512TokenPrefillBoundaries() async throws {
        let source = Data(ExternalMLXEngine.workerProgram.utf8).base64EncodedString()
        let script = """
            import ast, base64, sys, types
            tree = ast.parse(base64.b64decode('\(source)').decode())
            prefill = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'prefill')
            generate = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'generate_pass')
            callback = next(n for n in generate.body if isinstance(n, ast.FunctionDef) and n.name == 'prefill_progress')
            factory = ast.parse('def factory():\\n prefill_pool_cleared = 0\\n return None').body[0]
            factory.body[-1:] = [callback, ast.Return(value=ast.Name(id='prefill_progress', ctx=ast.Load()))]
            core = types.ModuleType('mlx.core'); mlx = types.ModuleType('mlx'); mlx.core = core
            sys.modules['mlx'] = mlx; sys.modules['mlx.core'] = core
            clears, forwards, progress = [], [], []
            core.clear_cache = lambda: clears.append(True)
            core.eval = lambda value: None
            class Tokens:
                def __getitem__(self, value): return self
            core.array = lambda value: Tokens()
            cache = types.SimpleNamespace(state=[])
            state = {'model': lambda tokens, cache: forwards.append(True)}
            ns = {'state': state, 'stop_requested': types.SimpleNamespace(is_set=lambda: False),
                  'mx': core, 'prefill_offset': 0, 'report_prefill': progress.append}
            module = ast.fix_missing_locations(ast.Module(body=[prefill, factory], type_ignores=[]))
            exec(compile(module, '<worker>', 'exec'), ns)
            ns['prefill']([cache], list(range(1536)), progress.append)
            assert len(forwards) == 12 and len(clears) == 3
            assert progress[-1] == 1536
            clears.clear()
            ns['prefill']([cache], list(range(440)), progress.append)
            assert len(clears) == 0, 'short final piece is cleared at decode transition'
            clears.clear(); progress.clear()
            callback = ns['factory']()
            for count in (128,256,384,512,640,768,896,1024,1152): callback(count, 1152)
            assert len(clears) == 2 and progress[-1] == 1152
            print('pool clearing follows 512-token boundaries; progress and evaluated pieces are preserved')
            """
        let result = await ExternalMLXEngine.runProcess(URL(fileURLWithPath: "/usr/bin/python3"), ["-c", script])
        switch result {
        case .success(let data): XCTAssertTrue(String(decoding: data, as: UTF8.self).contains("512-token boundaries"))
        case .failure(let error): XCTFail("Worker boundary fixture failed: \(error)")
        }
    }
}

extension ExternalMLXEngineTests {
    func testCancellingMemoryMeasurementAbandonsOnlyTheReadOnlyRequest() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let gate = root.appendingPathComponent("memory-gate")
        let path = Data(gate.path.utf8).base64EncodedString()
        _ = try installFakeInterpreter(in: root, script: """
            #!/usr/bin/python3
            import base64, json, os, sys, time
            gate = base64.b64decode('\(path)').decode()
            first = True
            print(json.dumps({'event': 'ready'}), flush=True)
            for line in sys.stdin:
                request = json.loads(line)
                op = request['op']
                if op == 'shutdown': break
                if op == 'memory_status':
                    if first:
                        first = False
                        open(gate + '.ready', 'w').close()
                        while not os.path.exists(gate + '.release'): time.sleep(0.005)
                    print(json.dumps({'id': request['id'], 'ok': True,
                        'allocator_active_bytes': 1024, 'allocator_cache_bytes': 256,
                        'process_peak_resident_bytes': 4096}), flush=True)
            """)
        let session = try ExternalMLXEngine.Session.start(in: .init(root: root))
        let request = Task { try await session.memoryStatus() }
        let deadline = ContinuousClock.now.advanced(by: .seconds(5))
        while !FileManager.default.fileExists(atPath: gate.path + ".ready"), ContinuousClock.now < deadline { await Task.yield() }
        XCTAssertTrue(FileManager.default.fileExists(atPath: gate.path + ".ready"))
        request.cancel()
        do { _ = try await request.value; XCTFail("Cancelled poll must not return a measurement") }
        catch { XCTAssertTrue(error is CancellationError) }
        let stillRunning = await session.isRunning
        XCTAssertTrue(stillRunning, "A read-only memory poll must not unload the worker on Pause or Stop")
        try Data().write(to: URL(fileURLWithPath: gate.path + ".release"))
        let measured = try await session.memoryStatus()
        XCTAssertEqual(measured.active, 1024); XCTAssertEqual(measured.cache, 256); XCTAssertEqual(measured.footprint, 4096)
        await session.shutdown()
    }
}

extension ExternalMLXEngineTests {
    @MainActor
    func testDeliverNowThroughExternalAdapterKeepsCheckpointAndOrderedMessages() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            for phase in ["deliver", "deliver-prefill", "deliver-reasoning", "deliver-race"] {
                let root = try makeRoot()
                defer { try? FileManager.default.removeItem(at: root) }
                let (model, inspection) = try agentFixture(root, mode: phase)
                let workspace = root.appendingPathComponent("project")
                try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
                let store = try ChatStore(unavailableReason: "Interrupted external fixture")
                let thread = try store.createThread(mode: .temporary)
                thread.projectPath = workspace.path
                ProjectAccessPolicy.apply(.allowFileEdits, to: thread)
                thread.workspaceAccessMode = .fullAccessAndCommands
                thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false; thread.agentInstructionsEnabled = false
                thread.thinkingEnabled = phase == "deliver-reasoning"; thread.maxTokens = 512; thread.kvCacheMode = .off
                let engine = LLMEngine(packageProbe: { _ in inspection })
                let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
                runtime.chatAccess = store.persistence
                let controller = ChatController(persistence: store.persistence)
                do {
                    try await runtime.load(model)
                    XCTAssertTrue(controller.send(prompt: "Inspect and update the fixture.", images: [], videos: [], docs: [], thread: thread, runtime: runtime))
                    for _ in 0..<400 where !engine.liveExternalGenerationProgress.hasStarted { try await Task.sleep(for: .milliseconds(10)) }
                    XCTAssertTrue(controller.isGenerating)
                    for text in ["First message", "Second message", "Third message"] {
                        XCTAssertTrue(controller.enqueue(prompt: text, images: [], videos: [], docs: [], scheduledFor: nil,
                            disposition: .steerCurrentRun, thread: thread, runtime: runtime))
                    }
                    let queued = try XCTUnwrap(thread.visibleQueuedTurns.first)
                    XCTAssertTrue(controller.deliverNow(queued, in: thread)); XCTAssertFalse(controller.deliverNow(queued, in: thread))
                    for _ in 0..<1000 where controller.isGenerating { try await Task.sleep(for: .milliseconds(10)) }
                    XCTAssertFalse(controller.isGenerating)
                    XCTAssertEqual(thread.sortedMessages.filter { $0.isUser && $0.content.hasSuffix("message") }.map(\.content),
                        ["First message", "Second message", "Third message"])
                    XCTAssertEqual(FileManager.default.fileExists(atPath: workspace.appendingPathComponent("complete.txt").path), ["deliver", "deliver-race"].contains(phase))
                    let interrupted = thread.messages.filter { $0.stoppedAgentPassDisplayText?.contains(String(localized: "Interrupted")) == true }
                    XCTAssertEqual(interrupted.count, phase == "deliver-prefill" ? 0 : 1)
                    XCTAssertFalse(thread.messages.contains { $0.isTool && $0.toolName == "write_file" && $0.content.contains("incomplete") })
                    XCTAssertTrue(engine.isExternalMLXLoaded)
                    XCTAssertGreaterThan(engine.lastQwenPassMetrics?.reusedPrefixTokens ?? 0, 0)
                    let workerRoot = try XCTUnwrap(model.externalEngine).layout.interpreter.deletingLastPathComponent()
                    XCTAssertTrue(FileManager.default.fileExists(atPath: workerRoot.appendingPathComponent("after-request.json").path))
                    try await runtime.unload(); try store.shutdown()
                } catch {
                    await controller.stopAndWait(using: runtime); try? await runtime.unload(); try? store.shutdown(); throw error
                }
            }
        }
    }
}

extension ExternalMLXEngineTests {
    func testProductionWorkerSoftStopRetainsEvaluatedPrefixAndImmutableCheckpoint() async throws {
        let source = Data(ExternalMLXEngine.workerProgram.utf8).base64EncodedString()
        let script = """
        import ast, base64, copy, sys, threading, types, time
        nodes = [n for n in ast.parse(base64.b64decode('\(source)').decode()).body
                 if isinstance(n, ast.FunctionDef) and n.name in ('codec_harmony_template', 'codec_id', 'requested_cache_epoch', 'common_prefix', 'reusable_cache', 'prefill', 'interrupted_cache_entry', 'generate_pass')]
        assert len(nodes) == 8, 'Every extracted worker dependency must be present'
        copies, allocations = [], []
        class Input:
            def __init__(self, values): self.values = values
            def __getitem__(self, _): return self
        class Cache:
            def __init__(self, values, trimmable): self.values, self.trimmable = list(values), trimmable
            @property
            def nbytes(self): return len(self.values)
            @property
            def offset(self): return len(self.values)
            @property
            def state(self): return [self.values]
            def __deepcopy__(self, memo):
                copies.append(self.nbytes); return Cache(self.values, self.trimmable)
        module = types.ModuleType('mlx_lm.models.cache')
        module.can_trim_prompt_cache = lambda cache: all(c.trimmable for c in cache)
        def trim(cache, count):
            for c in cache: c.values = c.values[:-count] if count else c.values
        module.trim_prompt_cache = trim
        def allocate(*a, **k): allocations.append(1); return [Cache([], True), Cache([], True)]
        module.make_prompt_cache = allocate
        sys.modules['mlx_lm.models.cache'] = module
        core = types.ModuleType('mlx.core'); core.array = Input
        core.eval = lambda _: None; core.clear_cache = lambda: None; core.synchronize = lambda: None
        mlx = types.ModuleType('mlx'); mlx.core = core
        sys.modules['mlx'] = mlx; sys.modules['mlx.core'] = core
        sampling = types.ModuleType('mlx_lm.sample_utils')
        sampling.make_sampler = lambda **k: None; sampling.make_logits_processors = lambda **k: []
        sys.modules['mlx_lm.sample_utils'] = sampling
        stop_requested, preserve_checkpoint_requested = threading.Event(), threading.Event()
        def model(inputs, cache):
            for c in cache: c.values += inputs.values
            if during == 'prefill' and len(cache[0].values) > 64: stop_requested.set()
        def generate(model, tokenizer, prompt, prompt_cache, **options):
            model(Input(prompt), cache=prompt_cache)
            for i in range(4):
                for c in prompt_cache: c.values.append(900+i)
                yield types.SimpleNamespace(token=900+i, text='x', generation_tokens=i+1, generation_tps=10, finish_reason='stop')
                if during == 'decode': stop_requested.set()
        lm = types.ModuleType('mlx_lm'); lm.stream_generate = generate; sys.modules['mlx_lm'] = lm
        def reply(**event):
            if during == 'prefill' and event.get('event') == 'prompt_progress' and event.get('processed_tokens',0) >= 128:
                stop_requested.set()
        prepare_prompt = lambda request, generation=True: request['tokens'] if generation else request['tokens'][:-32]
        budget_processor = lambda *a: None
        tokenizer = types.SimpleNamespace(decode=lambda *a, **k:'x', eos_token_ids=[])
        state = {'model': model, 'tokenizer': tokenizer, 'path': 'fixture', 'adapter': None}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), '<production-worker>', 'exec'))
        key = ('fixture', None)
        for trimmable in (False, True):
            for during in ('prefill', 'decode'):
                for oversized in (False, True):
                    stop_requested.clear(); preserve_checkpoint_requested.set(); copies.clear(); allocations.clear()
                    CHECKPOINT_BYTES = 256 if oversized else 100000
                    original = list(range(64)); prompt = list(range(640))
                    live = [Cache(original, trimmable), Cache(original, trimmable)]
                    checkpoint = (original, [Cache(original, False), Cache(original, False)]) if not trimmable else None
                    state['prompt_cache'] = {'key': key, 'tokens': original, 'live': live if trimmable else None, 'checkpoint': checkpoint}
                    result = generate_pass({'id':1, 'tokens': prompt, 'prompt_progress':True, 'interruptible_pass':True})
                    assert result['stopped'], result
                    entry = state['prompt_cache']
                    if trimmable:
                        assert entry['live'] is live and not copies
                        assert all(c.values == entry['tokens'] for c in entry['live'])
                    else:
                        saved = entry['checkpoint']
                        assert saved and all(c.values == saved[0] for c in saved[1])
                        expected = 64 if during == 'prefill' or oversized else 608
                        assert len(saved[0]) == expected, (during, oversized, len(saved[0]))
                        assert all(c.values == original for c in checkpoint[1])
                        assert all(n <= CHECKPOINT_BYTES for n in copies), copies
                    next_cache, reused = reusable_cache(prompt + [1000], key)
                    assert reused >= 64 and not allocations, (trimmable, during, oversized, reused)
                    assert all(c.values == (prompt + [1000])[:reused] for c in next_cache)
        preserve_checkpoint_requested.clear()
        result = interrupted_cache_entry(key, prompt, [], live, None, None, True)
        assert result['live'] is None and result['checkpoint'] is None
        print('prefix retained')
        """
        let result = await ExternalMLXEngine.runProcess(URL(fileURLWithPath: "/usr/bin/python3"), ["-c", script])
        guard case .success(let data) = result else { return XCTFail("Production cache fixture: \(result)") }
        XCTAssertEqual(String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines), "prefix retained")
    }
}


extension ExternalMLXEngineTests {
    @MainActor
    func testExternalRepetitionTerminalTrimsBeforeCodecValidationAndPausesThirdPass() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            let (model, inspection) = try agentFixture(root, mode: "repetition")
            let workspace = root.appendingPathComponent("project")
            try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
            let store = try ChatStore(unavailableReason: "Repetition transport fixture")
            let thread = try store.createThread(mode: .temporary)
            thread.projectPath = workspace.path; ProjectAccessPolicy.apply(.allowFileEdits, to: thread)
            thread.workspaceAccessMode = .fullAccessAndCommands
            thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false; thread.agentInstructionsEnabled = false
            thread.thinkingEnabled = false; thread.maxTokens = 0; thread.kvCacheMode = .off
            let engine = LLMEngine(packageProbe: { _ in inspection })
            let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
            runtime.chatAccess = store.persistence
            let controller = ChatController(persistence: store.persistence)
            do {
                try await runtime.load(model)
                XCTAssertTrue(controller.send(prompt: "Inspect the fixture.", images: [], videos: [], docs: [], thread: thread, runtime: runtime))
                for _ in 0..<1500 where controller.isGenerating { try await Task.sleep(for: .milliseconds(10)) }
                XCTAssertFalse(controller.isGenerating)
                let record = try XCTUnwrap(thread.runRecords.first { $0.kind == "agent" })
                XCTAssertEqual(record.status, .pausedResumable)
                XCTAssertEqual(record.runtimeState?.repetitiveGenerationPassesStorage, 3)
                XCTAssertEqual(thread.messages.filter { $0.toolName == "generation_notice" }.count, 3)
                XCTAssertEqual(record.runtimeState?.executionTrace.filter { $0.summary.contains("period=5") && $0.summary.contains("zone=tool_arguments") }.count, 3)
                XCTAssertTrue(record.runtimeState?.toolHistory.isEmpty == true)
                XCTAssertFalse(thread.messages.contains { $0.role == "assistant" && $0.content.contains("<function=") })
                XCTAssertEqual(record.runtimeState?.executionTrace.filter {
                    $0.summary.hasPrefix("repetition_cut ") && $0.summary.contains("cache=external_checkpoint retainedPrefixTokens=90")
                }.count, 3)
                XCTAssertTrue(engine.isExternalMLXLoaded)
                try await runtime.unload(); try store.shutdown()
            } catch {
                await controller.stopAndWait(using: runtime); try? await runtime.unload(); try? store.shutdown(); throw error
            }
        }
    }
}

extension ExternalMLXEngineTests {
    func testBuild293StopAfterDoneCancelsOptionalReceiptWithoutWaitingForDiagnosticWork() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let marker = root.appendingPathComponent("diagnostic-cancelled")
        _ = try installFakeInterpreter(in: root, script: """
            #!/usr/bin/python3
            import base64, json, pathlib, sys
            marker = pathlib.Path(base64.b64decode('\(Data(marker.path.utf8).base64EncodedString())').decode())
            def say(value): print(json.dumps(value), flush=True)
            say({'event': 'ready'})
            generation = None
            for line in sys.stdin:
                request = json.loads(line)
                op = request['op']
                if op == 'load': say({'id': request['id'], 'ok': True, 'architecture': 'fixture', 'seconds': 0.01})
                elif op == 'generate':
                    generation = request['id']
                    say({'id': generation, 'event': 'prepared_metrics', 'prompt_tokens': 10, 'reused_tokens': 0, 'context_measurement': {'pending': True}})
                    say({'id': generation, 'event': 'token', 'text': 'answer'})
                    say({'id': generation, 'ok': True, 'event': 'done', 'tokens': 1, 'generate_seconds': 0.1, 'prompt_tokens': 10, 'reused_tokens': 0})
                elif op == 'cancel_context':
                    marker.write_text('cancelled')
                    # Even a valid late receipt cannot revive the cleared owner.
                    say({'id': generation, 'event': 'context_measurement', 'context_measurement': {'counts': {'messages': 10}, 'adjustment': 0, 'approximate': False}})
                elif op == 'shutdown':
                    say({'id': request.get('id'), 'event': 'shutdown', 'ok': True}); break
            """)
        let session = try ExternalMLXEngine.Session.start(in: .init(root: root))
        do {
        _ = try await session.load(package: root.appendingPathComponent("fixture"))
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
        let pass = ContextInspectionPass(recorder: recorder, id: recorder.begin(backend: "External MLX"))
        let stream = try await session.chatStream(messages: [["role": "user", "content": "fixture"]], parameters: .init(), template: [:], contextLimit: 8192, inspection: pass)
        var answer = ""
        for try await event in stream { if case .chunk(let text) = event { answer += text } }
        XCTAssertEqual(answer, "answer")
        await session.cancelContextMeasurement(runID: UUID())
        try await Task.sleep(for: .milliseconds(25))
        XCTAssertFalse(FileManager.default.fileExists(atPath: marker.path), "A delayed cancellation of another run must not cancel this receipt")
        let allowCancelWrite = DispatchSemaphore(value: 0)
        await session.holdContextCancelWriteForTesting { _ = allowCancelWrite.wait(timeout: .now() + 1) }
        let start = ContinuousClock.now
        await session.stop()
        allowCancelWrite.signal()
        XCTAssertLessThan(ContextInspectionRecorder.seconds(start.duration(to: .now)), 0.2)
        let workerIsRunning = await session.isRunning
        XCTAssertTrue(workerIsRunning)
        let deadline = ContinuousClock.now.advanced(by: .seconds(2))
        while !FileManager.default.fileExists(atPath: marker.path), ContinuousClock.now < deadline { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertTrue(FileManager.default.fileExists(atPath: marker.path))
        await recorder.finishMeasurements()
        XCTAssertNil(recorder.snapshot.passes.last?.tokenBreakdown)
        await session.shutdown()
        } catch { await session.shutdown(); throw error }
    }
}

extension ExternalMLXEngineTests {
    @MainActor
    func testBuild293SamplingChangesKeepExternalWorkerAndWeightsEvenWhenFullResetWouldFail() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            let (initial, inspection) = try chatFixture(root, behavior: "reset_failure", recordsGeneration: true)
            var model = initial; model.externalEngine?.confirmed = true
            let engine = LLMEngine(packageProbe: { _ in inspection })
            let loaded = await engine.load(model, from: model.sourceURL)
            XCTAssertTrue(loaded, engine.errorMessage ?? "")
            let store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
            defer { try? store.shutdown() }
            let thread = try store.createThread(mode: .local)
            thread.agentMode = false; thread.maxTokens = 24
            let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), memoryStore: PersistentMemoryStore(globalRootURL: root.appendingPathComponent("memory")))
            func generate() async throws -> [String: Any] {
                let expected = GenerationPolicy.parameters(for: ChatGenerationSettings(thread: thread, model: model))
                let (_, stream) = try await engine.externalChatStream(messages: [["role": "user", "content": "fixture"]], parameters: expected,
                    thinkingEnabled: false, reasoningStrength: .none, chat: thread.runtimeDescriptor.identity)
                for try await _ in stream {}
                await engine.generationFinished()
                let lines = try String(contentsOf: root.appendingPathComponent("generation-requests.jsonl"), encoding: .utf8).split(separator: "\n")
                let request = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(try XCTUnwrap(lines.last).utf8)) as? [String: Any])
                let sampling = try XCTUnwrap(request["sampling"] as? [String: NSNumber])
                for (key, value) in [("temperature", expected.temperature), ("top_p", expected.topP), ("min_p", expected.minP)] {
                    XCTAssertEqual(try XCTUnwrap(sampling[key]).floatValue, value, accuracy: 0.000001, key)
                }
                for (key, value) in [("top_k", expected.topK), ("repetition_context_size", expected.repetitionContextSize),
                    ("presence_context_size", expected.presenceContextSize), ("frequency_context_size", expected.frequencyContextSize)] {
                    XCTAssertEqual(sampling[key]?.intValue, value, key)
                }
                for (key, value) in [("repetition_penalty", expected.repetitionPenalty), ("presence_penalty", expected.presencePenalty), ("frequency_penalty", expected.frequencyPenalty)] {
                    if let value { XCTAssertEqual(try XCTUnwrap(sampling[key]).floatValue, value, accuracy: 0.000001, key) }
                    else { XCTAssertNil(sampling[key], key) }
                }
                XCTAssertEqual(sampling["seed"]?.uint64Value, expected.seed)
                XCTAssertEqual((request["max_tokens"] as? NSNumber)?.intValue, expected.maxTokens)
                return request
            }
            do {
                let baseline = try await generate()
                var previous = try XCTUnwrap(baseline["cache_epoch"] as? NSNumber).uint64Value
                let edits: [(String, (ChatThread) -> Void)] = [
                    ("Custom", { $0.samplingStyleChoiceStorage = SamplingStylePreset.custom.rawValue }),
                    ("temperature", { $0.temperature = 0.42 }), ("topP", { $0.topP = 0.73 }),
                    ("topK", { $0.topK = 17 }), ("minP", { $0.minP = 0.08 }), ("seed", { $0.seed = 77 }),
                    ("repetition", { $0.repetitionPenalty = 1.13 }), ("repetitionWindow", { $0.repetitionContextSize = 19 }),
                    ("presence", { $0.presencePenalty = 0.24 }), ("presenceWindow", { $0.presenceContextSize = 23 }),
                    ("frequency", { $0.frequencyPenalty = 0.31 }), ("frequencyWindow", { $0.frequencyContextSize = 29 }),
                    ("maxTokens", { $0.maxTokens = 28 })]
                for (name, change) in edits {
                    try ConversationSamplingSettings.save(thread, store: store, runtime: runtime, operation: "fixture " + name, change: change)
                    await engine.waitForSessionInvalidation()
                    XCTAssertTrue(engine.isModelLoaded, name); XCTAssertTrue(engine.isExternalMLXLoaded, name)
                    let request = try await generate()
                    let epoch = try XCTUnwrap(request["cache_epoch"] as? NSNumber).uint64Value
                    XCTAssertGreaterThan(epoch, previous, name); previous = epoch
                }
                let requests = try String(contentsOf: root.appendingPathComponent("generation-requests.jsonl"), encoding: .utf8).split(separator: "\n").map {
                    try XCTUnwrap(JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]) }
                XCTAssertEqual(requests.count, 14)
                let last = try XCTUnwrap(requests.last), final = try XCTUnwrap(last["sampling"] as? [String: NSNumber])
                for (key, expected) in [("temperature", 0.42), ("top_p", 0.73), ("top_k", 17), ("min_p", 0.08), ("seed", 77),
                    ("repetition_penalty", 1.13), ("repetition_context_size", 19), ("presence_penalty", 0.24),
                    ("presence_context_size", 23), ("frequency_penalty", 0.31), ("frequency_context_size", 29)] {
                    XCTAssertEqual(try XCTUnwrap(final[key]).doubleValue, expected, accuracy: 0.000001, key)
                }
                XCTAssertEqual((last["max_tokens"] as? NSNumber)?.intValue, 28)
                let controls = try String(contentsOf: root.appendingPathComponent("control-requests.jsonl"), encoding: .utf8).split(separator: "\n").map {
                    try XCTUnwrap(JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]) }
                XCTAssertEqual(Set(controls.compactMap { ($0["pid"] as? NSNumber)?.intValue }).count, 1)
                XCTAssertEqual(controls.filter { $0["op"] as? String == "load" }.count, 1)
                XCTAssertFalse(controls.contains { ["reset_session", "unload", "shutdown"].contains($0["op"] as? String ?? "") })
                let (_, preservation) = try await engine.withPreservedSubagentContinuation {
                    try ConversationSamplingSettings.save(thread, store: store, runtime: runtime, operation: "fixture child cache invalidation") { $0.temperature = 0.43 }
                }
                XCTAssertFalse(preservation.restored)
                let parent = try await generate()
                XCTAssertNil(parent["isolated_agent"], "Abandoning a stale parent cache must still leave child request mode")
                XCTAssertTrue(engine.isExternalMLXLoaded)
                // The former settings path demonstrably unloads this same fixture
                // when its reset fails. Privacy erasure keeps that truthful path.
                engine.invalidateSession(for: thread.runtimeDescriptor)
                await engine.waitForSessionInvalidation()
                XCTAssertFalse(engine.isModelLoaded)
                XCTAssertFalse(engine.isExternalMLXLoaded)
                await engine.unload()
            } catch { await engine.unload(); throw error }
        }
    }
}

extension ExternalMLXEngineTests {
    @MainActor func testBuild293SharedTextAnswerUsesExternalChatWithoutAgentLimitsAndJoins() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            let (original, inspection) = try chatFixture(root, recordsGeneration: true)
            var model = original; model.externalEngine?.confirmed = true
            let engine = LLMEngine(packageProbe: { _ in inspection })
            let loaded = await engine.load(model, from: model.sourceURL)
            XCTAssertTrue(loaded, engine.errorMessage ?? "")
            let store = try ChatStore(unavailableReason: "Build293 external answer fixture")
            let thread = try store.createThread(mode: .temporary)
            thread.thinkingEnabled = true; thread.reasoningStrength = .high; thread.samplingStyleChoiceStorage = "custom"
            thread.temperature = 0.43; thread.topP = 0.87; thread.topK = 23; thread.maxTokens = 1900
            do {
                let output = try await TextAnswerWorkflow.pass(engine: engine, chat: thread.runtimeDescriptor.identity,
                    system: "Exact frozen system", messages: [.init(role: "user", content: "Historical question"),
                        .init(role: "assistant", content: "Historical answer"), .init(role: "user", content: "One shared question")],
                    settings: TextAnswerSettings(ChatRunSettings(thread: thread, model: model))) { _, _ in }
                XCTAssertTrue(output.complete)
                XCTAssertEqual(output.answer, "Exact frozen system|Historical question|Historical answer|One shared question")
                let data = try Data(contentsOf: root.appendingPathComponent("generation-requests.jsonl"))
                let request = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
                let sampling = try XCTUnwrap(request["sampling"] as? [String: NSNumber])
                XCTAssertEqual(try XCTUnwrap(sampling["temperature"]).doubleValue, 0.43, accuracy: 0.00001)
                XCTAssertEqual(try XCTUnwrap(sampling["top_k"]).intValue, 23)
                XCTAssertEqual((request["max_tokens"] as? NSNumber)?.intValue, 1900)
                XCTAssertNil(request["reasoning_budget"]); XCTAssertNil(request["tools"])
                await engine.unload()
                XCTAssertTrue(engine.isModelLifecycleFullyReleased); XCTAssertEqual(engine.externalProcessMemoryBytes, 0)
                try store.shutdown()
            } catch { await engine.unload(); try? store.shutdown(); throw error }
        }
    }

    @MainActor func testBuild293SavedComparisonPairCannotRestoreExternalCodeAuthority() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let (original, _) = try chatFixture(root)
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: ExternalCatalog(model: original), externalEngineLayout: .init(root: root))
        await library.scan()
        let pending = try XCTUnwrap(library.models.first)
        let confirmed = try library.confirmExternalCode(for: pending)
        let pair = ComparisonConfiguration(left: try .init(model: confirmed, use: .single), right: try .init(model: confirmed, use: .single))
        XCTAssertEqual(try pair.models(in: library).count, 2)
        let bytes = try JSONEncoder().encode(pair)
        XCTAssertFalse(String(decoding: bytes, as: UTF8.self).contains("confirmed"))
        XCTAssertFalse(String(decoding: bytes, as: UTF8.self).contains("packageFingerprint"))
        let restarted = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: ExternalCatalog(model: original), externalEngineLayout: .init(root: root))
        await restarted.scan()
        let restored = try ComparisonConfiguration.decode(bytes)
        XCTAssertThrowsError(try restored.models(in: restarted))
        let renewed = try restarted.confirmExternalCode(for: try XCTUnwrap(restarted.models.first))
        XCTAssertTrue(renewed.canLoadInChat)
        XCTAssertEqual(try restored.models(in: restarted).map(\.id), [confirmed.id, confirmed.id])
    }
}

extension ExternalMLXEngineTests {
    @MainActor func testBuild293PlainExternalChatAutomaticUsesRemainingContextAndExplicitMaximum() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            let (original, inspection) = try chatFixture(root, recordsGeneration: true)
            var model = original; model.externalEngine?.confirmed = true
            let store = try ChatStore(unavailableReason: "Plain external output fixture")
            let thread = try store.createThread(mode: .temporary)
            thread.agentMode = false; thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false
            let engine = LLMEngine(packageProbe: { _ in inspection })
            let runtime = RuntimeCoordinator(engine: engine), controller = ChatController(persistence: store.persistence)
            runtime.chatAccess = store.persistence
            do {
                try await runtime.load(model)
                for requested in [0, 24] {
                    thread.maxTokens = requested
                    XCTAssertTrue(controller.send(prompt: "Original question \(requested)", images: [], videos: [], docs: [], thread: thread, runtime: runtime))
                    for _ in 0..<600 where controller.isGenerating { try await Task.sleep(for: .milliseconds(10)) }
                    XCTAssertFalse(controller.isGenerating)
                    let data = try Data(contentsOf: root.appendingPathComponent("generation-requests.jsonl"))
                    let line = try XCTUnwrap(String(decoding: data, as: UTF8.self).split(separator: "\n").last)
                    let request = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
                    XCTAssertEqual((request["max_tokens"] as? NSNumber)?.intValue, requested == 0 ? 8182 : requested)
                    XCTAssertNil(request["reasoning_budget"])
                    XCTAssertEqual(thread.maxTokens, requested)
                }
                await controller.stopAndWait(using: runtime); try await runtime.unload(); try store.shutdown()
            } catch { await controller.stopAndWait(using: runtime); try? await runtime.unload(); try? store.shutdown(); throw error }
        }
    }
}

extension ExternalMLXEngineTests {
    @MainActor
    func testP1BExternalAllocationRechecksPackageAndHeadroomAfterWait() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let previous = UserDefaults.standard.object(forKey: ModelMemoryPolicy.key)
            UserDefaults.standard.set(ModelMemoryPolicy.balanced.rawValue, forKey: ModelMemoryPolicy.key)
            defer { UserDefaults.standard.set(previous, forKey: ModelMemoryPolicy.key) }
            for changedSource in [false, true] {
                let root = try makeRoot(); defer { try? FileManager.default.removeItem(at: root) }
                let fixture = try chatFixture(root)
                var model = fixture.0; model.externalEngine?.confirmed = true
                let engine = LLMEngine(packageProbe: { _ in fixture.1 })
                engine.loadMemoryForTesting = (64 * ModelLoadMemory.gib, 0)
                var waited = false
                engine.waitForResourceAdmission = {
                    waited = true
                    if changedSource {
                        let file = model.sourceURL.appendingPathComponent("config.json")
                        let handle = try FileHandle(forWritingTo: file)
                        try handle.seekToEnd(); try handle.write(contentsOf: Data([32])); try handle.close()
                    } else { engine.loadMemoryForTesting = (64 * ModelLoadMemory.gib, 64 * ModelLoadMemory.gib) }
                }
                let loaded = await engine.load(model, from: model.sourceURL)
                XCTAssertTrue(waited, engine.errorMessage ?? "Never reached external admission")
                XCTAssertFalse(loaded)
                XCTAssertFalse(engine.isExternalMLXLoaded)
                XCTAssertTrue(changedSource ? engine.errorMessage?.contains("changed") == true : engine.errorMessage?.contains("Available now") == true,
                    engine.errorMessage ?? "No refusal")
                await engine.unload()
                XCTAssertTrue(engine.isModelLifecycleFullyReleased)
            }
        }
    }
}

final class ModelLoadAdmissionRegressionTests: XCTestCase {
    /// Qwen4-35B-A3B's text geometry: 10 of 40 layers attend fully, with a
    /// sparse-attention indexer; 30 Gated DeltaNet layers.
    private static let qwen4TextConfiguration: [String: Any] = [
        "model_type": "qwen4_moe_text", "num_hidden_layers": 40, "num_attention_heads": 16,
        "num_key_value_heads": 2, "head_dim": 256, "hidden_size": 2048, "dtype": "bfloat16",
        "layer_types": (0..<40).map { $0 % 4 == 3 ? "full_attention" : "linear_attention" },
        "indexer_head_dim": 128, "indexer_kv_heads": 1, "indexer_n_heads": 4, "indexer_compress_ratio": 4,
        "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
        "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 1_048_576]
    /// Rows of the 16 n-gram heads (consecutive primes from 10,000,000).
    private static let ngramRows = [10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141,
        10_000_169, 10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
        10_000_303, 10_000_339]

    /// A sparse, header-valid package of `totalBytes` whose first shard holds the
    /// n-gram tables of `bits`-bit affine quantization (group 64, 128 dims).
    private func qwen4Package(modelType: String = "qwen4_moe", bits: Int, totalBytes: Int64) async throws -> DiscoveredModel {
        let root = TestFixtureDirectory.root.appendingPathComponent("Qwen4Memory-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        let config: [String: Any] = ["model_type": modelType, "text_config": Self.qwen4TextConfiguration,
            "vision_config": ["model_type": "qwen4_moe_vision", "depth": 27, "hidden_size": 1152, "num_heads": 16],
            "quantization": ["group_size": 64, "bits": bits]]
        try JSONSerialization.data(withJSONObject: config).write(to: root.appendingPathComponent("config.json"))
        func header(_ tensors: [(String, String, [Int], Int)]) throws -> (Data, Int) {
            var object: [String: Any] = [:], offset = 0
            for (name, dtype, shape, bytes) in tensors {
                object[name] = ["dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes]]
                offset += bytes
            }
            var data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
            while data.count % 8 != 0 { data.append(0x20) }
            return (data, offset)
        }
        func write(_ name: String, _ tensors: [(String, String, [Int], Int)]) throws -> Int64 {
            let (data, payload) = try header(tensors)
            let url = root.appendingPathComponent(name)
            var length = UInt64(data.count).littleEndian
            FileManager.default.createFile(atPath: url.path, contents: Data(bytes: &length, count: 8) + data)
            let handle = try FileHandle(forWritingTo: url)
            try handle.truncate(atOffset: UInt64(8 + data.count + payload))
            try handle.close()
            return Int64(8 + data.count + payload)
        }
        let words = 128 * bits / 32
        let tables = Self.ngramRows.enumerated().flatMap { head, rows in
            let prefix = "model.layers.1.ple.ple_embedding.ngram_embedding.\(head)."
            return [(prefix + "weight", "U32", [rows, words], rows * words * 4),
                    (prefix + "scales", "BF16", [rows, 2], rows * 4), (prefix + "biases", "BF16", [rows, 2], rows * 4)]
        }
        let first = try write("model-00001-of-00002.safetensors", tables)
        var rest = Int(totalBytes - first)
        for _ in 0..<4 {
            let columns = 4_096, candidate = [("model.language_model.rest", "U8", [rest / columns, columns], rest / columns * columns),
                                              ("model.language_model.tail", "U8", [rest % columns], rest % columns)]
            let (data, _) = try header(candidate)
            rest = Int(totalBytes - first) - 8 - data.count
        }
        let columns = 4_096
        _ = try write("model-00002-of-00002.safetensors", [("model.language_model.rest", "U8", [rest / columns, columns], rest / columns * columns),
                                                           ("model.language_model.tail", "U8", [rest % columns], rest % columns)])
        var map = Dictionary(uniqueKeysWithValues: tables.map { ($0.0, "model-00001-of-00002.safetensors") })
        map["model.language_model.rest"] = "model-00002-of-00002.safetensors"
        map["model.language_model.tail"] = "model-00002-of-00002.safetensors"
        try JSONSerialization.data(withJSONObject: ["metadata": [:], "weight_map": map], options: [.sortedKeys])
            .write(to: root.appendingPathComponent("model.safetensors.index.json"))
        return DiscoveredModel(inspection: try await ModelPackageProbe.probe(at: root))
    }

    func testQwen4KVEstimateCountsIndexerKeysAndExactLinearState() throws {
        let layout = try XCTUnwrap(ModelLoadMemory.kvLayout(config: ["text_config": Self.qwen4TextConfiguration]))
        // 10 × (2 heads × 256 × K and V × 2 B) + 10 × (128 × 2 B keys + a quarter of that pooled).
        XCTAssertEqual(layout.perToken, 20_480 + 3_200)
        // 30 × (32 × 128 × 128 fp32 recurrent state + 3 × 8,192 bf16 convolution channels).
        XCTAssertEqual(layout.fixed, 30 * (2_097_152 + 49_152))
    }

    func testQwen4NGramTablesStayInTheEstimateWhileTheDiskModeIsOff() async throws {
        XCTAssertTrue(MLXDiskBackedTables.keepsNGramTablesOnDisk)
        XCTAssertEqual(MLXDiskBackedTables.runtimeStorage, .disk)
        MLXDiskBackedTables.keepsNGramTablesOnDiskForTesting = false
        defer { MLXDiskBackedTables.keepsNGramTablesOnDiskForTesting = nil }
        XCTAssertEqual(MLXDiskBackedTables.runtimeStorage, .memory)
        let threeBit = try await qwen4Package(bits: 3, totalBytes: 25_218_044_006)
        XCTAssertEqual(threeBit.preparedMetadata.diskBackedWeightBytes, 0)
        XCTAssertEqual(ModelLoadMemory.estimate(model: threeBit, context: 32_768).weights, 25_218_044_006)
    }

    /// The loaded model counts what the runtime actually keeps on disk: its
    /// fallback to memory makes the whole package resident again.
    func testLoadedQwen4CountsWhatTheRuntimeKeptOnDisk() async throws {
        let model = try await qwen4Package(bits: 3, totalBytes: 25_218_044_006)
        XCTAssertEqual(model.preparedMetadata.diskBackedWeightBytes, 8_960_172_816)
        let inspection = try await ModelPackageProbe.probe(at: model.sourceURL)
        let onDisk = model.refreshed(with: inspection, diskBackedParameterBytes: 8_960_172_816)
        XCTAssertEqual(onDisk.preparedMetadata.residentWeightBytes(onDisk.sizeBytes), 16_257_871_190)
        let fellBack = model.refreshed(with: inspection, diskBackedParameterBytes: 0)
        XCTAssertEqual(fellBack.preparedMetadata.residentWeightBytes(fellBack.sizeBytes), 25_218_044_006)
        XCTAssertEqual(ModelLoadMemory.estimate(model: fellBack, context: 8_192).weights, 25_218_044_006)
        XCTAssertEqual(fellBack.preparedMetadata.revision, model.preparedMetadata.revision)
        let notReported = model.refreshed(with: inspection)
        XCTAssertEqual(notReported.preparedMetadata.diskBackedWeightBytes, 8_960_172_816)
    }

    func testQwen4NGramTablesStayOnDiskInEveryMemoryVerdict() async throws {
        let gib = ModelLoadMemory.gib, used = 6 * gib
        let threeBit = try await qwen4Package(bits: 3, totalBytes: 25_218_044_006)
        let fourBit = try await qwen4Package(bits: 4, totalBytes: 32_200_000_000)
        XCTAssertEqual(threeBit.sizeBytes, 25_218_044_006)
        XCTAssertEqual(threeBit.preparedMetadata.diskBackedWeightBytes, 8_960_172_816)
        XCTAssertEqual(fourBit.preparedMetadata.diskBackedWeightBytes, 11_520_222_192)
        XCTAssertEqual(threeBit.preparedMetadata.residentWeightBytes(threeBit.sizeBytes), 16_257_871_190)
        XCTAssertEqual(MLXDiskBackedTables.onDiskBytes(architecture: "qwen4_moe", tableBytes: 8_960_172_816, enabled: false), 0)

        enum Verdict: Equatable { case fits, needsLoadAnyway, tooBig }
        func verdict(_ estimate: ModelLoadMemory.Estimate, physical: UInt64) -> Verdict {
            let request = ModelLoadMemory.Request(modelName: "Qwen4", estimate: estimate, policy: .balanced,
                                                  physical: physical, used: used)
            return !request.needsConfirmation ? .fits : request.exceedsPhysicalMemory ? .tooBig : .needsLoadAnyway
        }
        // Standard policy, 6 GiB already in use.
        let expected: [(DiscoveredModel, UInt64, Verdict, Verdict)] = [
            (threeBit, 32 * gib, .fits, .needsLoadAnyway), (threeBit, 24 * gib, .needsLoadAnyway, .tooBig),
            (fourBit, 32 * gib, .fits, .tooBig), (fourBit, 24 * gib, .needsLoadAnyway, .tooBig)]
        for (model, physical, onDisk, resident) in expected {
            for context in [8_192, 16_384] {
                let estimate = ModelLoadMemory.estimate(model: model, context: context)
                XCTAssertEqual(estimate.weights, UInt64(model.sizeBytes) - model.preparedMetadata.diskBackedWeightBytes)
                let allResident = ModelLoadMemory.Estimate(weights: UInt64(model.sizeBytes), kvPerToken: estimate.kvPerToken,
                    kvFixed: estimate.kvFixed, overhead: gib, context: context)
                XCTAssertEqual(verdict(estimate, physical: physical), onDisk, "\(model.sizeBytes) \(physical / gib) GiB \(context)")
                XCTAssertEqual(verdict(allResident, physical: physical), resident, "\(model.sizeBytes) \(physical / gib) GiB \(context)")
            }
        }
        XCTAssertEqual(ModelLoadMemory.estimate(model: threeBit, context: 8_192).total, 17_589_988_694)
        XCTAssertEqual(ModelLoadMemory.estimate(model: threeBit, context: 16_384).total, 17_783_975_254)
        // The default window on a 32 GiB Mac grows from 32K to 128K; the load
        // admits its first 32K, about 18.2 GB instead of 27.2 GB.
        let base = ModelLoadMemory.estimate(model: threeBit, context: 32_768)
        XCTAssertEqual(base.total, 18_171_948_374)
        XCTAssertEqual(ModelLoadMemory.defaultContext(base: base, upper: 262_144, physical: 32 * gib), 131_072)
        let resident = ModelLoadMemory.Estimate(weights: UInt64(threeBit.sizeBytes), kvPerToken: base.kvPerToken,
            kvFixed: base.kvFixed, overhead: gib, context: 32_768)
        XCTAssertEqual(ModelLoadMemory.defaultContext(base: resident, upper: 262_144, physical: 32 * gib), 32_768)
    }

    /// Qwen4 declares 1,048,576 tokens. A window above 256K is offered only
    /// where the whole window fits: weights, full cache and reserve in this
    /// Mac's memory, weights, cache and runtime in Metal's working set
    /// (78% measured on a 32 GiB Mac, macOS's 75% above). The automatic
    /// window stays at most 256K.
    func testQwen4ContextCeilingFollowsTheDeclarationAndThisMacsMemory() async throws {
        let gib = ModelLoadMemory.gib
        let threeBit = try await qwen4Package(bits: 3, totalBytes: 25_218_044_006)
        let fourBit = try await qwen4Package(bits: 4, totalBytes: 32_179_115_760)
        XCTAssertEqual(threeBit.contextLength, 1_048_576)
        XCTAssertEqual(ModelLoadMemory.contextSteps.suffix(3), [262_144, 524_288, 1_048_576])
        func workingSet(_ physical: UInt64) -> UInt64 { physical / 100 * (physical <= 32 * gib ? 78 : 75) }
        // (model, GiB, offered ceiling, automatic window)
        let expected: [(DiscoveredModel, UInt64, Int, Int)] = [
            (threeBit, 32, 262_144, 131_072), (threeBit, 64, 1_048_576, 262_144),
            (threeBit, 128, 1_048_576, 262_144), (threeBit, 256, 1_048_576, 262_144),
            (fourBit, 32, 262_144, 32_768), (fourBit, 64, 1_048_576, 262_144),
            (fourBit, 128, 1_048_576, 262_144), (fourBit, 256, 1_048_576, 262_144)]
        let defaults = try XCTUnwrap(UserDefaults(suiteName: "Qwen4Ceiling-\(UUID())"))
        for (model, size, ceiling, automatic) in expected {
            let physical = size * gib
            let label = "\(model.sizeBytes) at \(size) GiB"
            XCTAssertEqual(ModelLoadMemory.maximumContext(model: model, physical: physical, policy: .balanced,
                gpuWorkingSet: workingSet(physical)), ceiling, label)
            for tokens in [524_288, 1_048_576] {
                let whole = ModelLoadMemory.estimate(model: model, context: tokens)
                let request = ModelLoadMemory.Request(modelName: model.name, estimate: whole, policy: .balanced,
                                                      physical: physical, used: nil)
                let fits = ModelLoadMemory.fitsWholeWindow(model: model, tokens: tokens, physical: physical,
                    policy: .balanced, gpuWorkingSet: workingSet(physical))
                XCTAssertEqual(fits, tokens <= ceiling, "\(label) \(tokens)")
                print("Qwen4 ceiling: \(label), \(tokens) tokens: total \(ModelLoadMemory.size(whole.total)), "
                    + "with reserve \(ModelLoadMemory.size(request.required)), offered \(fits)")
            }
            let chosen = HostMemory.Tier(physicalBytes: physical, workingSetPercent: size <= 32 ? 78 : 75)
            HostMemory.$tierForTesting.withValue(chosen) {
                defaults.removeObject(forKey: ModelLoadMemory.contextKey)
                XCTAssertEqual(ModelLoadMemory.selectedContext(model: model, defaults: defaults, physical: physical),
                               automatic, label)
                // A saved 1M choice is kept where it fits and lowered where it does not.
                defaults.set([model.id: 1_048_576], forKey: ModelLoadMemory.contextKey)
                XCTAssertEqual(ModelLoadMemory.selectedContext(model: model, defaults: defaults, physical: physical),
                               ceiling, label)
            }
        }
        // The full 1M cache: 1,048,576 × 23,680 B plus 30 linear-attention states.
        XCTAssertEqual(ModelLoadMemory.estimate(model: threeBit, context: 1_048_576).kv,
                       1_048_576 * 23_680 + 30 * (2_097_152 + 49_152))
        // On a 32 GiB Mac 1M is far past physical memory with either package.
        for model in [threeBit, fourBit] {
            let request = ModelLoadMemory.Request(modelName: model.name,
                estimate: ModelLoadMemory.estimate(model: model, context: 1_048_576), policy: .balanced,
                physical: 32 * gib, used: 6 * gib)
            XCTAssertTrue(request.needsConfirmation)
            XCTAssertGreaterThan(request.required, 32 * gib)
            XCTAssertFalse(request.exceedsPhysicalMemory, "the model itself still fits; the window does not")
        }
        // The automatic rule never goes past 256K, even with room for 1M.
        let base = ModelLoadMemory.estimate(model: threeBit, context: 32_768)
        XCTAssertEqual(ModelLoadMemory.defaultContext(base: base, upper: 1_048_576, physical: 256 * gib), 262_144)
        XCTAssertEqual(ContextMeterPresentation.compact(524_288), "512K")
        XCTAssertEqual(ContextMeterPresentation.compact(1_048_576), "1M")
    }

    /// Only Qwen4 is offered more than 256K: another model that declares 1M
    /// keeps the standard ceiling, and a declaration below it is still a cap.
    func testOtherArchitecturesKeepTheStandardContextCeiling() async throws {
        let gib = ModelLoadMemory.gib
        let other = try await qwen4Package(modelType: "qwen3_5_moe", bits: 3, totalBytes: 25_218_044_006)
        XCTAssertEqual(other.contextLength, 1_048_576)
        XCTAssertEqual(ModelLoadMemory.maximumContext(model: other, physical: 256 * gib, policy: .balanced,
            gpuWorkingSet: 192 * gib), 262_144)
        let qwen4 = try await qwen4Package(bits: 3, totalBytes: 25_218_044_006)
        XCTAssertEqual(ModelLoadMemory.maximumContext(model: qwen4, physical: 256 * gib, policy: .balanced,
            gpuWorkingSet: 192 * gib), 1_048_576)
        // No working-set reading: physical memory alone decides.
        XCTAssertEqual(ModelLoadMemory.maximumContext(model: qwen4, physical: 64 * gib, policy: .balanced,
            gpuWorkingSet: nil), 1_048_576)
        XCTAssertEqual(LLMEngine.contextCapChoices(window: 1_048_576, selected: 0).prefix(2), [524_288, 262_144])
        XCTAssertEqual(LLMEngine.contextCapChoices(window: nil, selected: 0).first, 262_144)
    }

    func testOnlyQwen4MoEPackagesKeepTablesOnDisk() async throws {
        let other = try await qwen4Package(modelType: "qwen3_5_moe", bits: 3, totalBytes: 25_218_044_006)
        XCTAssertEqual(other.preparedMetadata.diskBackedWeightBytes, 0)
        XCTAssertEqual(other.preparedMetadata.residentWeightBytes(other.sizeBytes), 25_218_044_006)
        XCTAssertTrue(MLXDiskBackedTables.isNGramTable("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.15.biases"))
        XCTAssertFalse(MLXDiskBackedTables.isNGramTable("model.layers.1.ple.key_proj.weight"))
        XCTAssertFalse(MLXDiskBackedTables.isNGramTable("model.layers.1.ple.ple_embedding.ngram_embedding.weight"))
    }

    private func model() throws -> DiscoveredModel {
        let configuration = Data(#"{"num_hidden_layers":48,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"dtype":"bfloat16"}"#.utf8)
        let root = TestFixtureDirectory.root.appendingPathComponent("Admission-\(UUID())")
        let metadata = PreparedModelMetadata.prepare(at: root, format: .mlxSafetensors,
            configuration: configuration, allowCompatibilityRead: false)
        return DiscoveredModel(name: "Qwen admission fixture", inspection: .init(canonicalURL: root,
            format: .mlxSafetensors, architecture: "qwen3", kind: .llm,
            capabilities: .init(contextWindow: 32_768), weightLayout: nil,
            sizeBytes: 14 * Int64(ModelLoadMemory.gib), incompatibilities: [], preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true, preparedMetadata: metadata))
    }

    @MainActor
    func testSmallerContextUsesRealEstimatorAndDisplayedBudgetInOneDialog() async throws {
        let model = try model(), gib = ModelLoadMemory.gib
        let defaults = MemoryOnlyTestDefaults()
        defaults.register(defaults: [ModelMemoryPolicy.key: "balanced",
                                    ModelLoadMemory.contextKey: [model.id: 32_768]])
        var dialogs = 0
        let plan = try await ModelLoadMemory.plan(model: model, confirmation: { request in
            dialogs += 1
            guard dialogs == 1 else { XCTFail("Stable headroom must not show another dialog"); return .cancel }
            guard let smaller = request.smallerContext else { XCTFail("Expected a fitting context"); return .cancel }
            let estimate = ModelLoadMemory.estimate(model: model, context: smaller)
            XCTAssertEqual(estimate, request.estimate.atContext(smaller))
            XCTAssertLessThanOrEqual(ModelLoadMemory.add(estimate.total, request.reserve), request.available!)
            XCTAssertGreaterThan(ModelLoadMemory.add(estimate.atContext(smaller + 1024).total, request.reserve), request.available!)
            return .smallerContext
        }, physical: 32 * gib, used: 12 * gib, defaults: defaults)
        XCTAssertEqual(dialogs, 1)
        XCTAssertFalse(plan.overcommit)
        XCTAssertLessThan(plan.context, 32_768)
        XCTAssertEqual(plan.admitted, plan.context)
    }

    func testNoSmallerOfferWhenRealEstimatorCannotFitMinimumOrUsageIsUnknown() throws {
        let model = try model(), gib = ModelLoadMemory.gib
        for used: UInt64? in [nil, 20 * gib, 32 * gib] {
            let request = ModelLoadMemory.Request(modelName: model.name,
                estimate: ModelLoadMemory.estimate(model: model, context: 32_768),
                policy: .balanced, physical: 32 * gib, used: used)
            XCTAssertTrue(request.needsConfirmation)
            XCTAssertNil(request.smallerContext)
        }
    }

    @MainActor
    func testSmallerContextKeepsFreshAllocationCheckAndExplicitOvercommitChoice() async throws {
        let model = try model(), gib = ModelLoadMemory.gib
        let defaults = MemoryOnlyTestDefaults()
        defaults.register(defaults: [ModelMemoryPolicy.key: "balanced",
                                    ModelLoadMemory.contextKey: [model.id: 32_768]])
        var dialogs = 0
        let plan = try await ModelLoadMemory.plan(model: model, confirmation: { _ in
            dialogs += 1
            return .smallerContext
        }, physical: 32 * gib, used: 12 * gib, defaults: defaults)
        XCTAssertEqual(dialogs, 1)
        XCTAssertThrowsError(try plan.validateFreshHeadroom(model: model, physical: 32 * gib, used: 24 * gib))
        let overcommit = try await ModelLoadMemory.plan(model: model, confirmation: { _ in .loadAnyway },
            physical: 32 * gib, used: 24 * gib, defaults: defaults)
        XCTAssertTrue(overcommit.overcommit, "Admission remains the user's decision")
        XCTAssertNoThrow(try overcommit.validateFreshHeadroom(model: model, physical: 32 * gib, used: 24 * gib))
    }
}


extension ExternalMLXEngineTests {
    /// The control thread's acknowledgement precedes joined generation cleanup.
    /// Keep a real owned child as well, so Unload/Quit must join the whole launch.
    private func installStopLifecycleWorker(_ root: URL, mode: String = "cooperative") throws {
        _ = try installFakeInterpreter(in: root, script: """
            #!/usr/bin/python3
            import json, os, signal, subprocess, sys, time
            if 'MODEL_REMAPPING' in sys.argv[-1]:
                print('{"executable":"/fixture/python3","python":"3.12","mlx":"0.32","mlx_lm":"0.31","architectures":["external_fixture"]}', flush=True)
                sys.exit(0)
            child = subprocess.Popen(['/bin/sh', '-c', "trap '' TERM; exec /bin/sleep 120"])
            if '\(mode)' == 'ack-only': signal.signal(signal.SIGTERM, signal.SIG_IGN)
            active, generation, previous, passes = False, None, None, 0
            def reply(**fields):
                print(json.dumps(fields), flush=True)
            def record(op):
                with open('\(root.path)/lifecycle.jsonl', 'a') as log:
                    log.write(json.dumps(dict(op=op, pid=os.getpid(), child=child.pid,
                                             active=active, passes=passes)) + '\\n')
            for line in sys.stdin:
                request = json.loads(line)
                op, rid = request['op'], request.get('id')
                if op == 'load':
                    reply(id=rid, ok=True, architecture='external_fixture', seconds=0.0, custom_code=True)
                elif op == 'count': reply(id=rid, ok=True, prompt_tokens=10)
                elif op == 'generate':
                    passes += 1
                    active, generation = True, rid
                    record(op)
                    if passes == 1:
                        reply(id=rid, event='token', text='before')
                    else:
                        # Old frames must never contaminate the next pass.
                        reply(id=previous, event='token', text='replayed')
                        reply(id=previous, ok=True, event='done', stopped=True, tokens=99)
                        reply(id=rid, event='token', text='fresh')
                        active = False
                        reply(id=rid, ok=True, event='done', stopped=False, tokens=1)
                elif op == 'stop':
                    reply(id=rid, ok=True, event='stopping')
                    record('ack')
                    if not active:
                        record(op)
                        continue
                    if '\(mode)' == 'ack-only':
                        while True: time.sleep(120)
                    time.sleep(0.3)
                    reply(id=generation, event='token', text='late')
                    active, previous = False, generation
                    record('joined')
                    reply(id=generation, ok=True, event='done', tokens=2,
                          stopped='\(mode)' != 'done-race', seconds=0.3)
                elif op == 'unload': reply(id=rid, ok=True)
                if op != 'generate': record(op)
            """)
    }

    private func lifecycleRecords(_ root: URL) throws -> [[String: Any]] {
        try String(contentsOf: root.appendingPathComponent("lifecycle.jsonl"), encoding: .utf8)
            .split(separator: "\n").map { try XCTUnwrap(JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]) }
    }

    func testStopJoinsGenerationSuppressesLateChatOutputAndNeverReplaysOnReuse() async throws {
        for mode in ["cooperative", "done-race"] {
            let root = try makeRoot()
            defer { try? FileManager.default.removeItem(at: root) }
            try installStopLifecycleWorker(root, mode: mode)
            let session = try ExternalMLXEngine.Session.start(in: .init(root: root))
            addTeardownBlock { await session.shutdown() }
            let identity = try XCTUnwrap(MCPProcessTree.identity(of: session.processIdentifier))
            let stream = try await session.chatStream(messages: [["role": "user", "content": "first"]],
                parameters: GenerateParameters(), template: [:], contextLimit: 8192)
            var iterator = stream.makeAsyncIterator()
            guard case .chunk(let first)? = try await iterator.next() else { return XCTFail("Missing first token") }
            XCTAssertEqual(first, "before")
            let started = ContinuousClock.now
            await session.stop()
            XCTAssertGreaterThanOrEqual(started.duration(to: .now), .milliseconds(250), "Stopping is not the joined Done")
            XCTAssertLessThan(started.duration(to: .now), .seconds(6))
            var late = "", completions = 0
            while let event = try await iterator.next() {
                if case .chunk(let text) = event { late += text }
                if case .info(let info) = event {
                    completions += 1
                    XCTAssertEqual(info.stopReason, .cancelled, "The local Stop wins a Done already in flight")
                }
            }
            XCTAssertEqual(late, "", "No token or normalizer tail is presented after Stop")
            XCTAssertEqual(completions, 1)
            let cost = await session.lastGenerationCost
            XCTAssertNil(cost, "A locally stopped pass is not a successful generation cost")
            XCTAssertEqual(MCPProcessTree.identity(of: session.processIdentifier), identity)
            let running = await session.isRunning
            XCTAssertTrue(running, "A cooperative Stop retains the loaded worker")
            let records = try lifecycleRecords(root)
            XCTAssertEqual(records.last?["active"] as? Bool, false)
            XCTAssertEqual(records.filter { $0["op"] as? String == "generate" }.count, 1)
            var fresh = ""
            for try await event in try await session.chatStream(messages: [["role": "user", "content": "second"]],
                parameters: GenerateParameters(), template: [:], contextLimit: 8192) {
                if case .chunk(let text) = event { fresh += text }
            }
            XCTAssertEqual(fresh, "fresh")
            XCTAssertEqual(try lifecycleRecords(root).filter { $0["op"] as? String == "generate" }.count, 2)
            await session.shutdown()
            XCTAssertNil(MCPProcessTree.identity(of: session.processIdentifier))
        }
    }

    func testStopAcknowledgementWithoutDoneStillBoundsAndJoinsWorkerAndChild() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try installStopLifecycleWorker(root, mode: "ack-only")
        let session = try ExternalMLXEngine.Session.start(in: .init(root: root))
        addTeardownBlock { await session.shutdown() }
        let stream = try await session.chatStream(messages: [["role": "user", "content": "wait"]],
            parameters: GenerateParameters(), template: [:], contextLimit: 8192)
        var iterator = stream.makeAsyncIterator()
        _ = try await iterator.next()
        // The generate record is written immediately after the first token.
        for _ in 0..<200 where !FileManager.default.fileExists(atPath: root.appendingPathComponent("lifecycle.jsonl").path) {
            try await Task.sleep(for: .milliseconds(10))
        }
        let childPID = try XCTUnwrap(try lifecycleRecords(root).first?["child"] as? Int32)
        let child = try XCTUnwrap(MCPProcessTree.identity(of: childPID))
        let started = ContinuousClock.now
        let first = Task { await session.stop() }
        first.cancel() // Cancellation cannot skip the join.
        async let second: Void = session.stop()
        await first.value
        await second
        XCTAssertGreaterThanOrEqual(started.duration(to: .now), .seconds(5))
        XCTAssertLessThan(started.duration(to: .now), .seconds(6))
        let running = await session.isRunning
        XCTAssertFalse(running)
        XCTAssertNil(MCPProcessTree.identity(of: session.processIdentifier))
        XCTAssertNotEqual(MCPProcessTree.identity(of: childPID), child)
        do { while let _ = try await iterator.next() { }; XCTFail("Unjoined generation must fail") }
        catch { }
        let reason = await session.shutdownReason
        XCTAssertEqual(reason, "Stop was not acknowledged within 5 s")
    }

    @MainActor
    func testStoppedResidentWorkerIsIdleAndReapedByUnloadAndRuntimeShutdown() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            for ending in ["unload", "quit-runtime"] {
                let root = try makeRoot()
                defer { try? FileManager.default.removeItem(at: root) }
                let (original, inspection) = try chatFixture(root)
                var model = original; model.externalEngine?.confirmed = true
                try installStopLifecycleWorker(root)
                let engine = LLMEngine(packageProbe: { _ in inspection })
                let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
                do {
                    try await runtime.load(model)
                    let store = try ChatStore(unavailableReason: "External lifecycle fixture")
                    defer { try? store.shutdown() }
                    let thread = try store.createThread(mode: .temporary)
                    let (_, stream) = try await engine.externalChatStream(messages: [["role": "user", "content": "stop"]],
                        parameters: engine.parameters(for: thread.runtimeDescriptor), thinkingEnabled: false,
                        reasoningStrength: .none, chat: thread.runtimeDescriptor.identity)
                    var iterator = stream.makeAsyncIterator()
                    _ = try await iterator.next()
                    let consumer = Task { while let _ = try await iterator.next() { } }
                    consumer.cancel()
                    await engine.generationFinished()
                    _ = await consumer.result
                    XCTAssertTrue(engine.isExternalMLXLoaded)
                    XCTAssertEqual(engine.phase, .ready)
                    let count = try await engine.externalPromptTokenCount(messages: [["role": "user", "content": "idle barrier"]],
                        thinkingEnabled: false, reasoningStrength: .none)
                    XCTAssertEqual(count, 10)
                    // The fixture may log the barrier just after answering it; take the
                    // baseline once the log is quiet so the idle check counts only idle traffic.
                    var records = try lifecycleRecords(root)
                    for _ in 0..<20 {
                        try await Task.sleep(for: .milliseconds(150))
                        let next = try lifecycleRecords(root)
                        if next.count == records.count { break }
                        records = next
                    }
                    let last = try XCTUnwrap(records.last)
                    XCTAssertEqual(last["active"] as? Bool, false)
                    let pid = try XCTUnwrap(last["pid"] as? Int32)
                    let childPID = try XCTUnwrap(last["child"] as? Int32)
                    let identity = try XCTUnwrap(MCPProcessTree.identity(of: pid))
                    let child = try XCTUnwrap(MCPProcessTree.identity(of: childPID))
                    func cpuNanoseconds() throws -> UInt64 {
                        var info = proc_taskinfo()
                        let size = Int32(MemoryLayout<proc_taskinfo>.size)
                        guard proc_pidinfo(pid, PROC_PIDTASKINFO, 0, &info, size) == size else {
                            throw ExternalMLXEngine.SessionError.closed
                        }
                        return info.pti_total_user + info.pti_total_system
                    }
                    let cpuBefore = try cpuNanoseconds(), wall = ContinuousClock.now
                    try await Task.sleep(for: .seconds(2))
                    let elapsed = wall.duration(to: .now)
                    let seconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
                    let percent = Double(try cpuNanoseconds() - cpuBefore) / 1e9 / seconds * 100
                    print("EXTERNAL STOP IDLE ending=\(ending) identity=\(identity) active=false cpuPercent=\(percent)")
                    XCTAssertLessThan(percent, 0.3, "A resident fixture waits on stdin without a polling loop")
                    XCTAssertEqual(MCPProcessTree.identity(of: pid), identity)
                    XCTAssertEqual(try lifecycleRecords(root).count, records.count, "Idle sends no requests")
                    if ending == "unload" { try await runtime.unload() }
                    else { try await runtime.shutdown(clearSharedMemory: false) }
                    XCTAssertTrue(engine.isModelLifecycleFullyReleased)
                    XCTAssertNil(MCPProcessTree.identity(of: pid))
                    XCTAssertNotEqual(MCPProcessTree.identity(of: childPID), child)
                } catch {
                    try? await runtime.shutdown(clearSharedMemory: false)
                    throw error
                }
            }
        }
    }
}


extension ExternalMLXEngineTests {
    func testProductionWorkerControlThreadAcknowledgesStopBeforeGenerationJoins() async throws {
        let source = Data(ExternalMLXEngine.workerProgram.utf8).base64EncodedString()
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        // Execute the real input thread, queue, dispatcher and shutdown protocol.
        // Only inference is replaced; no MLX imports or model weights are needed.
        _ = try installFakeInterpreter(in: root, script: """
            #!/usr/bin/python3
            import ast, base64
            program = ast.parse(base64.b64decode('\(source)').decode())
            replacement = ast.parse('''
            def op_generate(request):
                reply(id=request['id'], event='token', text='ready')
                assert stop_requested.wait(10), 'Stop did not reach inference'
                time.sleep(0.3)
                return dict(ok=True, event='done', stopped=True, tokens=1)
            ''').body[0]
            program.body = [replacement if isinstance(n, ast.FunctionDef) and n.name == 'op_generate' else n
                            for n in program.body]
            exec(compile(program, '<production-worker-control>', 'exec'))
            """)
        let session = try ExternalMLXEngine.Session.start(in: .init(root: root))
        addTeardownBlock { await session.shutdown() }
        let stream = try await session.chatStream(messages: [["role": "user", "content": "start"]],
            parameters: GenerateParameters(), template: [:], contextLimit: 8192)
        var iterator = stream.makeAsyncIterator()
        guard case .chunk(let text)? = try await iterator.next() else { return XCTFail("Missing ready token") }
        XCTAssertEqual(text, "ready")
        let started = ContinuousClock.now
        await session.stop()
        XCTAssertGreaterThanOrEqual(started.duration(to: .now), .milliseconds(250))
        guard case .info(let info)? = try await iterator.next() else { return XCTFail("Missing joined completion") }
        XCTAssertEqual(info.stopReason, .cancelled)
        let last = try await iterator.next()
        XCTAssertNil(last)
        let running = await session.isRunning
        XCTAssertTrue(running)
        await session.shutdown()
        XCTAssertNil(MCPProcessTree.identity(of: session.processIdentifier))
    }
}


extension ExternalMLXEngineTests {
    func testWorkerAttributesToolArgumentsAndLeavesEnvelopesInOther() async throws {
        let source = Data(ExternalMLXEngine.workerProgram.utf8).base64EncodedString()
        let script = """
            import ast, base64, json, queue, threading
            tree = ast.parse(base64.b64decode('\(source)').decode())
            names = ('context_token_breakdown', 'scaled_context_fallback', 'reasoning_deletions')
            nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
            class Tokenizer:
                style = 'xml'
                def encode(self, text, add_special_tokens=False): return list(text.encode('utf-8'))
                def apply_chat_template(self, messages, **kwargs):
                    out = ''
                    for message in messages:
                        out += '<' + message['role'] + '>' + message.get('content', '')
                        for call in message.get('tool_calls') or []:
                            if self.style == 'json': out += json.dumps(call, ensure_ascii=False)
                            else:
                                out += '<function=' + call['function']['name'] + '>'
                                for key in ('path', 'content'):
                                    out += '<parameter=' + key + '>' + call['function']['arguments'][key] + '</parameter>'
                                out += '</function>'
                        out += '</' + message['role'] + '>'
                    return out
            tokenizer = Tokenizer()
            ns = dict(json=json, state={'tokenizer': tokenizer}, codec_id=lambda state: None,
                      diagnostic_cancel_requested=threading.Event(), stop_requested=threading.Event(), inbox=queue.Queue())
            exec(compile(ast.Module(body=nodes, type_ignores=[]), '<context-worker>', 'exec'), ns)
            code = 'print("https://example.test/🙂")' + chr(10) + 'let total = 3.14 + 2.86'
            path = 'main.swift'
            messages = [dict(role='user', content='TASK'), dict(role='assistant', content='WRITE',
                tool_calls=[dict(function=dict(name='write_file', arguments=dict(content=code, path=path)))]),
                dict(role='tool', content='SAVED ' + code)]
            messages[1]['tool_calls'] *= 2
            for style in ('xml', 'json'):
                tokenizer.style = style
                rendered = tokenizer.apply_chat_template(messages)
                result = ns['context_token_breakdown'](dict(messages=messages, context_hints_omitted=False), tokenizer.encode(rendered))
                assert not result.get('scaled'), result
                expected = len((code if style == 'xml' else json.dumps(code, ensure_ascii=False)).encode('utf-8')) + len((path if style == 'xml' else json.dumps(path, ensure_ascii=False)).encode('utf-8'))
                expected *= 2
                assert result['counts']['toolCalls'] == expected, result
                assert result['counts']['results'] == len(('SAVED ' + code).encode('utf-8')), result
                assert result['counts']['other'] > 0
                assert sum(result['counts'].values()) == len(tokenizer.encode(rendered))
            print('tool call values attributed; envelopes remain Other; echoed results stay results')
            """
        let result = await ExternalMLXEngine.runProcess(URL(fileURLWithPath: "/usr/bin/python3"), ["-c", script])
        switch result {
        case .success(let data): XCTAssertTrue(String(decoding: data, as: UTF8.self).contains("envelopes remain Other"))
        case .failure(let error): XCTFail("Worker attribution fixture failed: \(error)")
        }
    }
}


extension ExternalMLXEngineTests {
    func testWorkerShortTokenLoopsUseTheSameThresholdAsNativeMLX() async throws {
        let source = Data(ExternalMLXEngine.workerProgram.utf8).base64EncodedString()
        let script = """
            import ast, base64
            tree = ast.parse(base64.b64decode('\(source)').decode())
            nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('new_cycle_detector', 'consume_cycle')]
            ns = {}; exec(compile(ast.Module(body=nodes, type_ignores=[]), '<cycles>', 'exec'), ns)
            for period in (1, 2, 4, 8, 200, 512):
                detector = ns['new_cycle_detector']()
                for index in range(17): assert ns['consume_cycle'](detector, 10000 + index, index + 1) is None
                threshold = 256 if period <= 8 else max(3072, period * 16)
                receipt = None
                for index in range(threshold + 128):
                    receipt = ns['consume_cycle'](detector, index % period, 18 + index)
                    if receipt: break
                assert receipt and receipt['period'] == period, receipt
                assert threshold <= index + 1 < threshold + (32 if period <= 8 else 128), receipt
                assert receipt['cut_byte'] == 17 + period, receipt
            detector = ns['new_cycle_detector']()
            for row in range(500):
                # Repeated indentation/separators between distinct statements.
                for token in [220] * 32 + [10000 + row, 198]:
                    assert ns['consume_cycle'](detector, token, 0) is None
            print('short loops cut within 300 tokens; long rule and realistic code are preserved')
            """
        let result = await ExternalMLXEngine.runProcess(URL(fileURLWithPath: "/usr/bin/python3"), ["-c", script])
        switch result {
        case .success(let data): XCTAssertTrue(String(decoding: data, as: UTF8.self).contains("within 300 tokens"))
        case .failure(let error): XCTFail("Worker cycle fixture failed: \(error)")
        }
    }
}
