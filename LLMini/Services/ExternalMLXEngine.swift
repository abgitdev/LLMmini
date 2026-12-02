import Foundation
import Darwin
import MLXLMCommon
import CryptoKit
import os

/// A separately installed MLX runtime that runs as its own process.
///
/// The pinned Swift runtime can only build the architectures compiled into this
/// app, so every new model family otherwise needs a new build. This engine moves
/// that knowledge outside the bundle: a model the Swift registry cannot build is
/// handed to a process whose package set the owner can update on its own.
/// Weights stay on this machine and nothing is sent anywhere; the engine is an
/// inference runtime, not a service.
enum ExternalMLXEngine {
    /// Activity only: buffered API3 bytes remain private until terminal validation.
    /// A fresh instance belongs to each pass; a finished producer cannot revive it.
    final class GenerationProgress: @unchecked Sendable {
        private let lock = NSLock()
        private var started = false
        private var finished = false
        let activity = GenerationTokenProgress()

        var hasStarted: Bool { lock.withLock { started } }
        func recordValidatedToken(decoded: String? = nil, countsAsToken: Bool = true, reasoningPrefix: String? = nil) {
            lock.withLock {
                guard !finished else { return }
                started = true
                if let reasoningPrefix { activity.prepare(renderedSuffix: reasoningPrefix) }
                activity.recordToken(decoded: decoded, countsAsToken: countsAsToken)
            }
        }
        func finish() {
            lock.withLock { started = false; finished = true; activity.finish() }
        }
    }

    /// Where an engine lives and which files inside it are allowed to run.
    struct Layout: Hashable, Sendable {
        let root: URL
        let adapter: ExternalModelAdapters.Package?
        let selectionBase: URL?

        init(root: URL, adapter: ExternalModelAdapters.Package? = nil, selectionBase: URL? = nil) {
            self.root = root.standardizedFileURL
            self.adapter = adapter
            self.selectionBase = selectionBase?.standardizedFileURL
        }

        /// The default location beside the app's other owner data.
        static func applicationSupport(
            _ directories: FileManager = .default,
            bundleIdentifier: String = LocalChatStore.directoryName
        ) -> Layout? {
            guard let support = try? directories.url(
                for: .applicationSupportDirectory, in: .userDomainMask,
                appropriateFor: nil, create: false
            ) else { return nil }
            return Layout(root: support
                .appendingPathComponent(bundleIdentifier, isDirectory: true)
                .appendingPathComponent("engines", isDirectory: true)
                .appendingPathComponent("mlx", isDirectory: true))
        }

        var interpreter: URL { root.appendingPathComponent("bin/python3") }

        /// Only the fixed path inside the engine directory is ever launched, and
        /// only when it resolves to a regular executable file. The target itself
        /// is allowed to sit outside: a `uv` environment links `bin/python3` to
        /// the interpreter it manages, so requiring the target to stay inside
        /// would reject every real engine. The resolved path is reported back so
        /// the interface can show which binary actually answered.
        func validatedInterpreter(_ manager: FileManager = .default) -> URL? {
            let resolved = interpreter.resolvingSymlinksInPath().standardizedFileURL
            guard let values = try? resolved.resourceValues(forKeys: [.isRegularFileKey]),
                  values.isRegularFile == true,
                  manager.isExecutableFile(atPath: resolved.path)
            else { return nil }
            return resolved
        }
    }

    /// What an installed engine reports about itself.
    struct Description: Codable, Hashable, Sendable {
        /// The binary that answered, after the engine's own links were resolved.
        let executable: String
        let python: String
        let mlx: String
        let mlxLM: String
        /// Architecture identifiers the engine can build, including the aliases
        /// its own remapping table resolves.
        let architectures: [String]
        var adapterDigest: String? = nil
        var adapterVersions: [String: String]? = nil
        var environmentFingerprint: String? = nil
        /// Content identity for measured memory advice across equivalent installs.
        /// Consent and drift validation still use the stricter instance fingerprint.
        var runtimeContentFingerprint: String? = nil

        private enum CodingKeys: String, CodingKey {
            case executable, python, mlx, architectures, adapterDigest, adapterVersions, environmentFingerprint, runtimeContentFingerprint
            case mlxLM = "mlx_lm"
        }

        func builds(_ architecture: String) -> Bool {
            architectures.contains(architecture)
        }
    }

    enum Status: Equatable, Sendable {
        case notInstalled
        case installed(Description)
        /// Present but not usable; carries the engine's own first error line.
        case unusable(String)
    }

    enum ProbeError: Error, Equatable, Sendable {
        case timedOut
        case launchFailed(String)
    }

    static let probeTimeout: TimeInterval = 30
    static let maximumProbeBytes = 512 * 1024

    /// Reports what the engine at `layout` can do. Never throws for an absent or
    /// broken engine: an owner who has not installed one is not an error.
    static func status(
        of layout: Layout,
        manager: FileManager = .default,
        run: (URL, [String]) async -> Result<Data, ProbeError> = { await runProcess($0, $1) }
    ) async -> Status {
        guard layout.validatedInterpreter(manager) != nil else {
            return .notInstalled
        }
        // Launched by its path inside the engine, never by the resolved target: a
        // virtual environment's interpreter derives its own prefix from the path
        // it was started with, and starting the base binary instead would leave
        // the engine's packages off the import path.
        if let adapter = layout.adapter, (try? adapter.revalidate()) == nil { return .unusable(FailureAdapterMessage) }
        let arguments = ["-c", describeProgram] + (layout.adapter.map { [$0.directory.path] } ?? [])
        switch await run(layout.interpreter, arguments) {
        case .failure(let error):
            return .unusable(Self.reason(for: error))
        case .success(let data):
            guard data.count <= maximumProbeBytes,
                  let description = try? JSONDecoder().decode(Description.self, from: data)
            else {
                return .unusable(String(localized: "The MLX engine did not describe itself."))
            }
            if let adapter = layout.adapter {
                guard description.adapterDigest == adapter.digest,
                      adapter.manifest.dependencies.allSatisfy({ description.adapterVersions?[$0.key] == $0.value })
                else { return .unusable(FailureAdapterMessage) }
            }
            return .installed(description)
        }
    }

    private static var FailureAdapterMessage: String {
        String(localized: "The model package or engine changed. Select the model again.")
    }

    private static func reason(for error: ProbeError) -> String {
        switch error {
        case .timedOut:
            String(localized: "The MLX engine did not answer within \(Int(probeTimeout)) seconds.")
        case .launchFailed(let detail):
            detail.isEmpty
                ? String(localized: "The MLX engine could not be started.")
                : detail
        }
    }

    /// Runs the interpreter with no inherited standard input. `transformers`
    /// asks "Do you wish to run the custom code? [y/N]" on stdin while loading a
    /// package that ships its own model code; a closed stdin makes that question
    /// fail instead of hanging or being answered by something other than the owner.
    static func runProcess(
        _ executable: URL, _ arguments: [String], timeout: TimeInterval = probeTimeout
    ) async -> Result<Data, ProbeError> {
        let process = Process()
        let launchInput = Pipe()
        let exit = FoundationProcessExit()
        process.terminationHandler = { _ in exit.signal() }
        process.executableURL = executable
        process.arguments = arguments
        let output = Pipe()
        let errors = Pipe()
        process.standardOutput = output
        process.standardError = errors
        process.standardInput = launchInput
        // A model package must never steer the engine through the environment.
        process.environment = ["PATH": "/usr/bin:/bin", "HOME": NSHomeDirectory(),
                               "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1"]
        let registry = TerminalBackgroundProcesses.shared
        let launch: TerminalBackgroundProcesses.Launch
        do { launch = try registry.beginLaunch() }
        catch { return .failure(.launchFailed(error.localizedDescription)) }
        process.environment?[launch.environmentEntry.0] = launch.environmentEntry.1
        defer {
            registry.finishLaunch(launch)
            try? launchInput.fileHandleForReading.close(); try? launchInput.fileHandleForWriting.close()
        }
        // Both pipes are drained by their own reader. Reading only after exit
        // stalls a child that fills a pipe buffer, and a readability handler
        // outlives the descriptor it reads once the child has gone.
        let limit = maximumProbeBytes
        var started = false
        do {
            try OwnedProcessLaunchGate.prepare(process)
            try registry.launch(launch) { try process.run() }
            started = true
            guard registry.observeLaunchRoot(launch, pid: process.processIdentifier) else { throw GitChildControl.CleanupFailure() }
            try registry.launch(launch) { try OwnedProcessLaunchGate.release(to: launchInput.fileHandleForWriting) }
            try? launchInput.fileHandleForWriting.close()
        } catch {
            _ = await registry.terminateLaunchAndWait(launch)
            if started { await exit.wait() }
            else { exit.signal() }
            for pipe in [output, errors] {
                try? pipe.fileHandleForReading.close()
                try? pipe.fileHandleForWriting.close()
            }
            return .failure(.launchFailed(error.localizedDescription))
        }
        registry.observeLaunchRoot(launch, pid: process.processIdentifier)
        try? output.fileHandleForWriting.close()
        try? errors.fileHandleForWriting.close()
        let outputReader = Task.detached { readBounded(output.fileHandleForReading, limit: limit) }
        let errorReader = Task.detached { readBounded(errors.fileHandleForReading, limit: limit) }
        let identity = MCPProcessTree.identity(of: process.processIdentifier)
        let leadsGroup = identity.map(MCPProcessTree.leadsOwnProcessGroup) ?? false
        let deadline = Date().addingTimeInterval(timeout)
        while process.isRunning, Date() < deadline, !Task.isCancelled {
            try? await Task.sleep(for: .milliseconds(50))
        }
        let interrupted = process.isRunning || Task.isCancelled
        // Join helpers before waiting for inherited pipe EOF. Keep a separate
        // cancellation deadline on drains even if a writer escapes its group.
        _ = await registry.terminateLaunchAndWait(launch)
        if let identity { _ = await MCPProcessTree.terminate(identity, leadsGroup: leadsGroup, grace: .milliseconds(200)).value }
        let drainDeadline = Task.detached {
            try? await Task.sleep(for: .milliseconds(250))
            if !Task.isCancelled { outputReader.cancel(); errorReader.cancel() }
        }
        let collected = await outputReader.value
        let failure = await errorReader.value
        drainDeadline.cancel(); await drainDeadline.value
        await exit.wait()
        if interrupted { return .failure(.timedOut) }
        guard process.terminationStatus == 0 else {
            let text = String(decoding: failure.suffix(4096), as: UTF8.self)
            return .failure(.launchFailed(text.split(separator: "\n").last.map(String.init) ?? ""))
        }
        return .success(collected)
    }

    /// Polling keeps cancellation independent of EOF: a descendant may still
    /// hold a write end after its interpreter has exited. Each reader owns and
    /// closes its read handle, including every error/cancellation path.
    private static func readBounded(_ handle: FileHandle, limit: Int) -> Data {
        defer { try? handle.close() }
        let fd = handle.fileDescriptor
        let flags = fcntl(fd, F_GETFL)
        guard flags >= 0, fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0 else { return Data() }
        var data = Data(), bytes = [UInt8](repeating: 0, count: 8192)
        while !Task.isCancelled {
            var event = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
            let ready = Darwin.poll(&event, 1, 50)
            if ready < 0 { if errno == EINTR { continue }; break }
            if ready == 0 { continue }
            let count = Darwin.read(fd, &bytes, bytes.count)
            if count < 0 {
                if errno == EINTR || errno == EAGAIN { continue }
                break
            }
            if count == 0 { break }
            data.append(contentsOf: bytes.prefix(min(count, max(0, limit - data.count))))
        }
        return data
    }

    /// Asks the engine what it is, without importing the model runtime: reading
    /// the installed module list is enough and keeps the probe fast.
    static let describeProgram = """
        import json, pathlib, sys, hashlib, importlib.metadata as md
        def runtime_content_fingerprint(distributions, interpreter):
            digest = hashlib.sha256(b"llmmini-runtime-content-v1")
            digest.update(hashlib.sha256(pathlib.Path(interpreter).read_bytes()).digest())
            for distribution in sorted(distributions, key=lambda d: d.metadata["Name"]):
                digest.update(json.dumps([distribution.metadata["Name"], distribution.version]).encode())
                for relative in sorted(distribution.files or [], key=str):
                    relative = pathlib.Path(relative)
                    # Installed entry-point shebangs and packaging metadata depend
                    # on the environment location; inference imports package files.
                    if relative.is_absolute() or ".." in relative.parts or any(
                        part == "__pycache__" or part.endswith((".dist-info", ".egg-info"))
                        for part in relative.parts):
                        continue
                    file = pathlib.Path(distribution.locate_file(relative))
                    if not file.is_file() or file.suffix == ".pyc":
                        continue
                    digest.update(json.dumps(str(relative)).encode())
                    digest.update(hashlib.sha256(file.read_bytes()).digest())
            return digest.hexdigest()
        import mlx_lm
        from mlx_lm.utils import MODEL_REMAPPING
        models = pathlib.Path(mlx_lm.__file__).parent / "models"
        helpers = {"base", "cache", "activations", "switch_layers", "rope_utils", "gated_delta",
                   "mla", "ssm", "pipeline", "bitlinear_layers", "gear", "interpolation_utils"}
        names = sorted(({p.stem for p in models.glob("*.py") if not p.stem.startswith("_")} - helpers)
                       | set(MODEL_REMAPPING))
        # Versions alone do not identify an environment edited in place. Include
        # installed file identities and Python source/RECORD content. No imports
        # of model or adapter code are needed to detect drift.
        fingerprint = hashlib.sha256(pathlib.Path(sys.executable).read_bytes())
        for distribution in sorted(md.distributions(), key=lambda d: d.metadata["Name"]):
            fingerprint.update((distribution.metadata["Name"] + "=" + distribution.version).encode())
            for relative in sorted(distribution.files or [], key=str):
                file = pathlib.Path(distribution.locate_file(relative))
                if not file.is_file() or file.suffix == ".pyc":
                    continue
                stat = file.stat()
                fingerprint.update((str(file) + ":" + str((stat.st_size, stat.st_mtime_ns, stat.st_ino))).encode())
                if file.suffix == ".py" or file.name == "RECORD":
                    fingerprint.update(file.read_bytes())
        extra = {"environmentFingerprint": fingerprint.hexdigest(),
                 "runtimeContentFingerprint": runtime_content_fingerprint(md.distributions(), sys.executable)}
        if len(sys.argv) > 1 and sys.argv[1]:
            import hashlib
            directory = pathlib.Path(sys.argv[1])
            digest = hashlib.sha256()
            for name in ("manifest.json", "adapter.py", "requirements.lock"):
                digest.update(name.encode() + bytes([0]) + (directory / name).read_bytes())
            manifest = json.loads((directory / "manifest.json").read_text())
            wheels = manifest.get("bundledWheels") or {}
            if not isinstance(wheels, dict) or len(wheels) > 4:
                raise ValueError("invalid_adapter_wheels")
            for name, expected in sorted(wheels.items()):
                if (not isinstance(name, str) or pathlib.Path(name).name != name
                        or not name.endswith(".whl") or len(name) > 200):
                    raise ValueError("invalid_adapter_wheel_name")
                file = directory / name
                if file.is_symlink() or not file.is_file() or not 0 < file.stat().st_size <= 16777216:
                    raise ValueError("invalid_adapter_wheel")
                data = file.read_bytes()
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError("adapter_wheel_changed")
                digest.update(name.encode() + bytes([0]) + data)
            names = [manifest["matches"]["model_type"]]
            extra.update({"adapterDigest": digest.hexdigest(),
                     "adapterVersions": {d.metadata["Name"]: d.version for d in md.distributions()}})
        json.dump({"executable": sys.executable,
                   "python": ".".join(map(str, sys.version_info[:3])),
                   "mlx": md.version("mlx"), "mlx_lm": md.version("mlx-lm"),
                   "architectures": names, **extra}, sys.stdout)
        """

    /// `uv` creates the environment and fills it. It is looked up in the places
    /// it installs itself into, because an app launched from Finder inherits
    /// almost no PATH.
    static func locateUV(_ manager: FileManager = .default) -> URL? {
        let candidates = [
            NSHomeDirectory() + "/.local/bin/uv",
            "/opt/homebrew/bin/uv",
            "/usr/local/bin/uv",
        ]
        for path in candidates where manager.isExecutableFile(atPath: path) {
            return URL(fileURLWithPath: path)
        }
        return nil
    }

    enum InstallationOutcome: Equatable, Sendable {
        case installed(Description)
        case missingUV
        case failed(String)
    }

    /// Creates the environment if needed and installs or upgrades the packages,
    /// then reports what the engine became. Long: the first run downloads a few
    /// hundred megabytes.
    static func install(
        into layout: Layout,
        manager: FileManager = .default,
        uv: URL? = nil,
        locate: (FileManager) -> URL? = locateUV,
        run: (URL, [String], TimeInterval) async -> Result<Data, ProbeError> = { await runProcess($0, $1, timeout: $2) },
        describe: (Layout) async -> Status = { await status(of: $0) }
    ) async -> InstallationOutcome {
        guard let uv = uv ?? locate(manager) else { return .missingUV }
        try? manager.createDirectory(at: layout.root.deletingLastPathComponent(),
                                     withIntermediateDirectories: true)
        if layout.validatedInterpreter(manager) == nil {
            let environment = environmentCommand(for: layout, uv: uv)
            if case .failure(let error) = await run(uv, Array(environment.dropFirst()), installationTimeout) {
                return .failed(reason(for: error))
            }
        }
        let install = installationCommand(for: layout, uv: uv)
        if case .failure(let error) = await run(uv, Array(install.dropFirst()), installationTimeout) {
            return .failed(reason(for: error))
        }
        switch await describe(layout) {
        case .installed(let description): return .installed(description)
        case .notInstalled: return .failed(String(localized: "The MLX engine could not be started."))
        case .unusable(let reason): return .failed(reason)
        }
    }

    static let installationTimeout: TimeInterval = 30 * 60

    /// The exact command that installs or updates an engine. Kept as data so the
    /// interface can show the owner what will run before anything runs.
    static func installationCommand(for layout: Layout, uv: URL) -> [String] {
        [uv.path, "pip", "install", "--python", layout.interpreter.path,
         "--upgrade", "mlx==0.32.4", "mlx-lm==0.32.2"]
    }

    /// Creating the environment is separate from filling it: the interpreter has
    /// to exist before packages can be installed into it.
    static func environmentCommand(for layout: Layout, uv: URL, python: String = "3.12") -> [String] {
        // A versioned install already owns this permanent directory and its
        // recovery marker. uv must keep both the marker and the pinned inode.
        let preserve = AppOwnedInstallationDirectory.isCurrentPreparation(at: layout.root, kind: "engine")
            ? ["--allow-existing"] : []
        return [uv.path, "venv"] + preserve + ["--python", python, layout.root.path]
    }
}

extension ExternalMLXEngine {
    /// The worker the engine runs, passed inline so nothing is ever written into
    /// the engine directory: it stays a plain environment, and this program is
    /// versioned with the app that sends it.
    ///
    /// Three things in it are load-bearing. `input` is replaced before anything
    /// else, because `transformers` asks whether to run a package's own model
    /// code on standard input and that channel carries the app's requests.
    /// Standard output is reserved for the protocol, so stray library prints are
    /// redirected to standard error. And a package whose configuration names its
    /// own loader is refused unless the request carries the owner's confirmation
    /// — released `mlx-lm` executes `model_file` with no flag of its own.
    static let workerProgram = #"""
        import builtins, json, queue, sys, threading, time, hashlib, pathlib, importlib.util

        def _no_input(*_a, **_k):
            raise RuntimeError("the engine never answers prompts; the app asks the owner")
        builtins.input = _no_input

        _stdout = sys.stdout
        sys.stdout = sys.stderr  # stray library prints must not corrupt the protocol

        def reply(**fields):
            _stdout.write(json.dumps(fields, ensure_ascii=False) + "\n")
            _stdout.flush()

        state = {"model": None, "tokenizer": None, "path": None, "adapter_versions": None}
        inbox, stop_requested = queue.Queue(), threading.Event()
        diagnostic_cancel_requested = threading.Event()
        preserve_checkpoint_requested = threading.Event()

        def read_stdin():
            for raw in sys.stdin:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    request = json.loads(raw)
                except Exception as error:
                    reply(ok=False, error="bad_request", detail=str(error)); continue
                diagnostic_cancel_requested.set()
                if request.get("op") == "cancel_context": continue
                # Stop is answered from this thread: the main one is inside a generation.
                if request.get("op") == "stop":
                    if request.get("preserve_checkpoint") is True: preserve_checkpoint_requested.set()
                    stop_requested.set()
                    reply(id=request.get("id"), ok=True, event="stopping")
                    continue
                if request.get("op") == "generate":
                    stop_requested.clear()
                    preserve_checkpoint_requested.clear()
                inbox.put(request)
            inbox.put(None)

        threading.Thread(target=read_stdin, daemon=True).start()

        def verified_adapter():
            if len(sys.argv) < 3 or not sys.argv[1]:
                return None
            directory = pathlib.Path(sys.argv[1])
            digest = hashlib.sha256()
            for name in ("manifest.json", "adapter.py", "requirements.lock"):
                file = directory / name
                if file.is_symlink() or not file.is_file() or not 0 < file.stat().st_size <= 2097152:
                    raise ValueError("invalid_adapter_file")
                digest.update(name.encode() + bytes([0]) + file.read_bytes())
            manifest = json.loads((directory / "manifest.json").read_text())
            wheels = manifest.get("bundledWheels") or {}
            if not isinstance(wheels, dict) or len(wheels) > 4:
                raise ValueError("invalid_adapter_wheels")
            for name, expected in sorted(wheels.items()):
                if (not isinstance(name, str) or pathlib.Path(name).name != name
                        or not name.endswith(".whl") or len(name) > 200):
                    raise ValueError("invalid_adapter_wheel_name")
                file = directory / name
                if file.is_symlink() or not file.is_file() or not 0 < file.stat().st_size <= 16777216:
                    raise ValueError("invalid_adapter_wheel")
                data = file.read_bytes()
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError("adapter_wheel_changed")
                digest.update(name.encode() + bytes([0]) + data)
            if digest.hexdigest() != sys.argv[2]:
                raise ValueError("adapter_changed")
            if manifest.get("apiVersion") not in (1, 2, 3):
                raise ValueError("unsupported_adapter_interface")
            import importlib.metadata as md
            versions = {d.metadata["Name"]: d.version for d in md.distributions()}
            if (any(md.version(k) != v for k, v in manifest["dependencies"].items())
                    or state["adapter_versions"] is not None and versions != state["adapter_versions"]):
                raise ValueError("adapter_dependencies_changed")
            state["adapter_versions"] = versions
            return directory, manifest

        def op_load(request):
            import pathlib
            state.pop("automatic_attention_kv8", None)
            state.pop("rendered_prompts", None)
            path = pathlib.Path(request["path"])
            config = json.loads((path / "config.json").read_text())
            adapter = verified_adapter()
            if adapter:
                if not request.get("allow_custom_code"):
                    return {"ok": False, "error": "custom_code_not_confirmed", "detail": "adapter.py"}
                directory, manifest = adapter
                for key, expected in manifest["matches"].items():
                    value = config
                    for component in key.split("."):
                        value = value[component]
                    actual = value if isinstance(value, str) else json.dumps(value, separators=(",", ":"))
                    if actual != expected:
                        raise ValueError("adapter_package_format_mismatch: " + key)
                spec = importlib.util.spec_from_file_location("llmmini_adapter", directory / "adapter.py")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                started = time.time()
                model, tokenizer = module.load_text(path)
                verified_adapter()
                state.update(model=model, tokenizer=tokenizer, path=str(path), adapter=module, prompt_cache=None, generation_cache_epoch=None)
                return {"ok": True, "seconds": round(time.time() - started, 3),
                        "architecture": config.get("model_type", ""), "custom_code": True}
            if any(config.get(key) for key in ("requires_runtime", "runtime", "loader")):
                return {"ok": False, "error": "unsupported_loader"}
            custom = config.get("model_file")
            if custom and not request.get("allow_custom_code"):
                return {"ok": False, "error": "custom_code_not_confirmed", "detail": str(custom)}
            from mlx_lm import load
            started = time.time()
            model, tokenizer = load(str(path))
            state.update(model=model, tokenizer=tokenizer, path=str(path), prompt_cache=None, generation_cache_epoch=None)
            return {"ok": True, "seconds": round(time.time() - started, 3),
                    "architecture": config.get("model_type", ""), "custom_code": bool(custom)}

        def prepare_prompt(request, generation=True):
            verified_adapter()
            if state["model"] is None:
                raise RuntimeError("no_model_loaded")
            # Tokenization is pure for a loaded tokenizer. Keep only bounded,
            # exact rendered requests, never a prefix or a semantic approximation.
            source = request.get("prompt")
            if source is None:
                source = {"messages": request["messages"], "template": request.get("template", {})}
            memo_key = (id(state["tokenizer"]), state["path"], generation,
                        hashlib.sha256(json.dumps(source, ensure_ascii=False,
                            separators=(",", ":")).encode()).digest())
            memo = state.setdefault("rendered_prompts", {})
            if memo_key in memo:
                tokens = memo.pop(memo_key)
                memo[memo_key] = tokens
                return list(tokens)
            wire = request.get("prompt")
            if wire is not None:
                if (wire.get("version"), wire.get("dialect")) not in ((2, None), (2, "ifm-json-v1"), (2, "qwen-xml-v1"), (3, "tokenizer-codec-v1"), (3, "default-json-v1")):
                    raise ValueError("unsupported_prompt_protocol")
                messages, tools, kwargs = wire["messages"], wire["tools"], dict(wire["template"])
                if wire["version"] == 3:
                    messages, kwargs = codec_prompt(wire, state)
                elif tools:
                    kwargs["tools"] = tools
            else:
                messages, kwargs = request["messages"], dict(request.get("template", {}))
            # Some templates require an explicit reasoning field on every past
            # assistant turn. Chat history contains the retained answer, so an
            # empty field states that no separate reasoning was retained.
            messages = [dict(message) for message in messages]
            if codec_id(state) == 'harmony-v1': messages = codec_harmony_history(messages)
            for message in messages:
                if message.get("role") == "assistant":
                    message.setdefault("reasoning_content", "")
            tokens = list(state["tokenizer"].apply_chat_template(
                messages, add_generation_prompt=generation, tokenize=True, **kwargs)
            )
            if len(tokens) <= 65536:
                while memo and (len(memo) >= 4 or sum(map(len, memo.values())) + len(tokens) > 131072):
                    memo.pop(next(iter(memo)))
                memo[memo_key] = tokens
            return list(tokens)

        def scaled_context_fallback(request, prompt):
            # No reproducible rendered spans: keep the measured engine total,
            # but do not invent a located system prompt or section allocation.
            return {"counts": {"other": len(prompt)}, "adjustment": 0, "approximate": True, "scaled": True}

        def reasoning_deletions(actual, comparison, candidates):
            if actual == comparison: return []
            if len(comparison) >= len(actual) or len(candidates) > 256: return None
            intervals, patterns, source_bytes, searched = set(), set(), 0, 0
            for candidate in candidates:
                if not candidate: continue
                pattern = candidate.encode('utf-8')
                source_bytes += len(pattern)
                if source_bytes > 2 * 1024 * 1024: return None
                if pattern in patterns: continue
                patterns.add(pattern)
                start = 0
                while start < len(actual):
                    searched += len(actual) - start
                    if searched > 64 * 1024 * 1024: return None
                    found = actual.find(pattern, start)
                    if found < 0: break
                    intervals.add((found, found + len(pattern)))
                    if len(intervals) > 512: return None
                    start = found + 1
            if not intervals: return None
            by_start = {}
            for a, b in intervals: by_start.setdefault(a, []).append((a, b))
            positions = sorted({0, len(actual)} | {value for span in intervals for value in span})
            states, state_count, compared = {0: {0: ((), False)}}, 1, 0
            def merge(a, b, path):
                nonlocal state_count
                bucket = states.setdefault(a, {})
                if b in bucket:
                    old, ambiguous = bucket[b]
                    bucket[b] = (old, ambiguous or path[1] or old != path[0])
                else:
                    state_count += 1
                    if state_count > 4096: return False
                    bucket[b] = path
                return True
            for index, a in enumerate(positions):
                if diagnostic_cancel_requested.is_set() or not inbox.empty(): return None
                for b, path in list(states.get(a, {}).items()):
                    if index + 1 < len(positions):
                        end = positions[index + 1]; size = end - a
                        if b + size <= len(comparison):
                            compared += size
                            if compared > 64 * 1024 * 1024: return None
                            if actual[a:end] == comparison[b:b + size] and not merge(end, b + size, path): return None
                    for left, right in by_start.get(a, []):
                        deleted = path[0]
                        if deleted and deleted[-1][1] == left: deleted = deleted[:-1] + ((deleted[-1][0], right),)
                        else: deleted += ((left, right),)
                        if not merge(right, b, (deleted, path[1])): return None
            proof = states.get(len(actual), {}).get(len(comparison))
            return list(proof[0]) if proof is not None and not proof[1] else None

        def context_token_breakdown(request, prompt):
            # Called only after Done is flushed. Input/range bounds, not a new
            # inference limit, contain this optional diagnostic calculation.
            try:
                def cancelled():
                    return diagnostic_cancel_requested.is_set() or stop_requested.is_set() or not inbox.empty()
                if cancelled(): return None
                module = state.get("adapter")
                if module and callable(getattr(module, "encode_agent", None)):
                    return scaled_context_fallback(request, prompt)
                wire = request.get("prompt")
                if wire is not None:
                    messages, tools, kwargs = wire["messages"], wire["tools"], dict(wire["template"])
                    if wire["version"] == 3: messages, kwargs = codec_prompt(wire, state)
                    elif tools: kwargs["tools"] = tools
                else: messages, kwargs = request["messages"], dict(request.get("template", {}))
                messages = [dict(message) for message in messages]
                if codec_id(state) == 'harmony-v1': messages = codec_harmony_history(messages)
                for message in messages:
                    if message.get("role") == "assistant": message.setdefault("reasoning_content", "")
                tokenizer = state["tokenizer"]
                rendered = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **kwargs)
                if not isinstance(rendered, str): return scaled_context_fallback(request, prompt)
                actual = rendered.encode("utf-8")
                if len(actual) > 2 * 1024 * 1024: return scaled_context_fallback(request, prompt)
                if cancelled(): return None
                if list(tokenizer.encode(rendered, add_special_tokens=False)) != list(prompt):
                    return scaled_context_fallback(request, prompt)
                can_render = len(actual) <= 512 * 1024
                approximate = (bool(kwargs.get("tools")) and not can_render) or request.get("context_hints_omitted", True)
                ranges = []
                def inserted(comparison):
                    comparison = comparison.encode("utf-8")
                    if actual == comparison or len(comparison) > len(actual): return None
                    start, end, other_end = 0, len(actual), len(comparison)
                    while start < min(end, other_end) and actual[start] == comparison[start]: start += 1
                    while start > 0 and ((start < len(actual) and actual[start] & 0xc0 == 0x80) or (start < len(comparison) and comparison[start] & 0xc0 == 0x80)): start -= 1
                    while end > start and other_end > start and actual[end - 1] == comparison[other_end - 1]:
                        end -= 1; other_end -= 1
                    while end < len(actual) and actual[end] & 0xc0 == 0x80: end += 1; other_end += 1
                    return (start, end) if other_end == start and start < end and actual[:start] + actual[end:] == comparison else None
                if can_render and kwargs.get("tools"):
                    comparison_kwargs = dict(kwargs)
                    comparison_kwargs["chat_template"] = tokenizer.get_chat_template(chat_template=kwargs.get("chat_template"), tools=kwargs["tools"])
                    comparison_kwargs["tools"] = []
                    comparison = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **comparison_kwargs)
                    span = inserted(comparison)
                    if span: ranges.append((*span, "tools"))
                    elif comparison != rendered: approximate = True
                if cancelled(): return None
                snippets = [{key: value for key, value in snippet.items() if key != "messageIndex"}
                            for snippet in request.get("context_snippets") or []]
                if wire is not None and (wire.get("dialect") == "default-json-v1" or codec_id(state) == "default-json-v1"):
                    snippets.append({"text": _DEFAULT_INSTRUCTIONS + json.dumps(wire["tools"], ensure_ascii=False, separators=(",", ":")), "category": "tools", "priority": 4})
                    for message in wire["messages"]:
                        if message.get("role") == "tool": snippets.append({"text": 'Tool result (data): ' + json.dumps({'id': message['tool_call_id'], 'content': message.get('content', '')}, ensure_ascii=False), "category": "results", "priority": 4})
                stripped, capture_index = [], 0
                for message_index, message in enumerate(messages):
                    group_index = capture_index; capture_index += 1
                    value = dict(message)
                    if message.get("role") == "assistant":
                        for field in ("reasoning_content", "thinking", "reasoning"):
                            if isinstance(message.get(field), str) and message[field]:
                                snippets.append({"text": message[field], "category": "reasoning", "priority": 5, "messageIndex": group_index})
                                value[field] = ""
                        content, kept, cursor = message.get("content", ""), "", 0
                        while isinstance(content, str):
                            left, right = content.find('<think>', cursor), content.find('</think>', cursor)
                            if left < 0 or right < left: break
                            snippets.append({'text': content[left + 7:right], 'category': 'reasoning', 'priority': 5, 'messageIndex': group_index})
                            kept += content[cursor:left + 7] + '</think>'; cursor = right + 8
                        if cursor: value['content'] = kept + content[cursor:]
                    stripped.append(value)
                    source = wire["messages"][message_index] if wire is not None and len(wire["messages"]) == len(messages) else message
                    if isinstance(source.get("content"), str): snippets.append({"text": source["content"], "category": "results" if source.get("role") == "tool" else "system" if source.get("role") == "system" else "messages", "priority": 0, "messageIndex": group_index})
                    if source.get("role") == "assistant":
                        for call in source.get("tool_calls") or []:
                            snippets.append({"text": "", "category": "messages", "priority": 0, "messageIndex": capture_index})
                            capture_index += 1
                            arguments = call.get("function", call).get("arguments", {})
                            if isinstance(arguments, str):
                                try: arguments = json.loads(arguments)
                                except (ValueError, TypeError): continue
                            if not isinstance(arguments, dict): continue
                            for key in sorted(arguments):
                                argument = arguments[key]
                                alternatives = [json.dumps(argument, ensure_ascii=False, separators=(",", ":")), json.dumps(argument, ensure_ascii=False)]
                                if isinstance(argument, str): alternatives.append(argument)
                                for text in dict.fromkeys(alternatives):
                                    # Priority 0 locates the value; priority 4
                                    # attributes it before ordinary message text.
                                    for priority in (0, 4): snippets.append({"text": text, "category": "toolCalls", "priority": priority, "messageIndex": capture_index})
                                capture_index += 1

                ranked = sorted(enumerate(snippets), key=lambda pair: (-pair[1].get("priority", 1), -len(pair[1].get("text", "").encode("utf-8")), pair[0]))
                groups, standalone = {}, []
                for pair in ranked:
                    index = pair[1].get("messageIndex")
                    if index is None: standalone.append(pair)
                    else: groups.setdefault(index, []).append(pair)
                selected_groups = sorted(groups)[:512]
                selected = {index for index, _ in standalone[:256]}
                for index in selected_groups:
                    selected.update(offset for offset, _ in groups[index][:256])
                    if len(groups[index]) > 256: approximate = True
                if len(groups) > 512 or len(standalone) > 256: approximate = True
                snippets = [pair for pair in ranked if pair[0] in selected]
                searched = snippet_bytes = 0
                def find(pattern, start, limit):
                    nonlocal searched, approximate
                    bound = min(limit, start + 64 * 1024 * 1024 - searched)
                    if bound <= start: approximate = True; return -1
                    found = actual.find(pattern, start, bound)
                    searched += (found + len(pattern) if found >= 0 else bound) - start
                    if found < 0 and bound < limit: approximate = True
                    return found
                candidates = list(dict.fromkeys(value['text'] for _, value in snippets if value.get('category') == 'reasoning' and isinstance(value.get('text'), str)))
                reasoning = tokenizer.apply_chat_template(stripped, add_generation_prompt=True, tokenize=False, **kwargs) if can_render and candidates else None
                proof = reasoning_deletions(actual, reasoning.encode('utf-8'), candidates) if reasoning is not None else None
                if proof is not None and any(a < right and b > left for a, b in proof for left, right, _ in ranges): proof = None
                if reasoning is not None and reasoning != rendered and proof is None: approximate = True
                if proof is not None: ranges.extend((a, b, 'reasoning') for a, b in proof)
                containers, cursor, container_bytes = {}, 0, 0
                argument_origin, argument_end, argument_ranges = None, 0, []
                for index in selected_groups:
                    if cancelled(): return None
                    is_argument = all(pair[1].get("category") == "toolCalls" for pair in groups[index])
                    if is_argument:
                        if argument_origin is None: argument_origin, argument_end, argument_ranges = cursor, cursor, []
                    elif argument_origin is not None:
                        cursor, argument_origin = max(cursor, argument_end), None
                    alternatives = sorted((pair for pair in groups[index] if pair[0] in selected and pair[1].get("priority", 1) == 0), key=lambda pair: len(pair[1]["text"].encode("utf-8")))
                    argument_match = None
                    for _, alternative in alternatives:
                        pattern = alternative["text"].encode("utf-8")
                        if not pattern: continue
                        if container_bytes + len(pattern) > 2 * 1024 * 1024: approximate = True; break
                        container_bytes += len(pattern)
                        start = argument_origin if is_argument else cursor
                        while start < len(actual):
                            found = find(pattern, start, len(actual))
                            if found < 0: break
                            end = found + len(pattern)
                            occupied = next(((a, b) for a, b, category in ranges if category == 'reasoning' and a <= found and b >= end), None)
                            if occupied is not None: start = max(end, occupied[1]); continue
                            occupied = next(((a, b) for a, b in argument_ranges if a < end and b > found), None) if is_argument else None
                            if occupied is not None: start = max(end, occupied[1]); continue
                            if is_argument:
                                if argument_match is None or found < argument_match[0]: argument_match = (found, end)
                            else: cursor = end; containers[index] = (found, end)
                            break
                        if index in containers: break
                    if argument_match is not None:
                        containers[index] = argument_match
                        argument_end = max(argument_end, argument_match[1]); argument_ranges.append(argument_match)
                    if is_argument and index not in containers: approximate = True
                for _, snippet in snippets:
                    if cancelled(): return None
                    text, category = snippet.get("text"), snippet.get("category")
                    if not isinstance(text, str) or not text: continue
                    pattern = text.encode('utf-8')
                    container = snippet.get("container")
                    container = container.encode('utf-8') if isinstance(container, str) else None
                    size = len(pattern) + (len(container) if container is not None else 0)
                    if snippet_bytes + size > 2 * 1024 * 1024: approximate = True; continue
                    snippet_bytes += size
                    start, limit = 0, len(actual)
                    if category == "reasoning":
                        if proof is None and find(pattern, 0, len(actual)) >= 0: approximate = True
                        continue
                    elif snippet.get("messageIndex") is not None:
                        bounds = containers.get(snippet["messageIndex"])
                        if bounds is None: continue
                        start, limit = bounds
                    elif container is not None:
                        start = find(container, 0, len(actual))
                        if start < 0: continue
                        limit = start + len(container)
                    while start < limit:
                        if cancelled(): return None
                        if len(ranges) >= 512: approximate = True; break
                        found = find(pattern, start, limit)
                        if found < 0: break
                        fragments = [(found, found + len(pattern))]
                        for left, right, _ in ranges:
                            uncovered = []
                            for a, b in fragments:
                                if b <= left or a >= right: uncovered.append((a, b))
                                else:
                                    if a < left: uncovered.append((a, left))
                                    if b > right: uncovered.append((right, b))
                            fragments = uncovered
                        if len(ranges) + len(fragments) > 512: approximate = True; break
                        ranges.extend((a, b, category) for a, b in fragments)
                        start = found + len(pattern)
                weights = {}
                def add(start, end, category):
                    if start < end: weights[category] = weights.get(category, 0) + len(tokenizer.encode(actual[start:end].decode('utf-8'), add_special_tokens=False))
                cursor = 0
                for start, end, category in sorted(ranges):
                    if cancelled(): return None
                    add(cursor, start, "other"); add(start, end, category); cursor = end
                add(cursor, len(actual), "other")
                measured, total = sum(weights.values()), len(prompt)
                counts = {key: int(value * total / measured) for key, value in weights.items()} if measured else {"other": total}
                remaining = total - sum(counts.values())
                fractions = sorted(weights, key=lambda key: (-(weights[key] * total / measured - counts[key]), key)) if measured else []
                for key in fractions[:remaining]: counts[key] += 1
                return {"counts": counts, "adjustment": total - measured, "approximate": approximate or total != measured}
            except Exception:
                return scaled_context_fallback(request, prompt)

        def terminal_context_measurement(request, result):
            # Reuse exact prepared IDs; never prepare or touch inference caches.
            if stop_requested.is_set() or diagnostic_cancel_requested.is_set() or not inbox.empty() or result.get("stopped") is True: return None
            previous = state.get("inspection_prompt")
            if previous is None or previous[0] != (state["path"], request.get("metrics_run_id")): return None
            return context_token_breakdown(request, previous[1])

        def op_count_text(request):
            text = request.get("text")
            if not isinstance(text, str) or len(text.encode("utf-8")) > 65536 + 64:
                raise ValueError("invalid_diagnostic_text")
            return {"ok": True, "raw_token_count": len(state["tokenizer"].encode(text, add_special_tokens=False))}

        def requested_cache_epoch(request):
            value = request.get("cache_epoch")
            return value if type(value) is int and 0 <= value <= 2**64 - 1 else None

        def op_count(request):
            count = len(prepare_prompt(request))
            return {"ok": True, "prompt_tokens": count}

        CHECKPOINT_BYTES = 3 * 1024 * 1024 * 1024

        def common_prefix(a, b):
            limit, index = min(len(a), len(b)), 0
            while index < limit and a[index] == b[index]:
                index += 1
            return index

        def reusable_cache(prompt, key, interruptible=False):
            import copy
            from mlx_lm.models.cache import can_trim_prompt_cache, trim_prompt_cache
            entry = state.get("prompt_cache")
            if not entry or entry["key"] != key:
                state["cache_note"] = "no cache entry" if not entry else "cache key changed"
                return None, 0
            live = entry.get("live")
            if live is not None and can_trim_prompt_cache(live):
                keep = min(common_prefix(entry["tokens"], prompt), len(prompt) - 1)
                offset = live[0].offset if hasattr(live[0], "offset") else len(entry["tokens"])
                if keep > 0 and offset >= keep:
                    trim_prompt_cache(live, offset - keep)
                    entry["live"] = None
                    return live, keep
            checkpoint = entry.get("checkpoint")
            if checkpoint is not None:
                tokens, cache = checkpoint
                if 0 < len(tokens) < len(prompt) and prompt[:len(tokens)] == tokens:
                    if interruptible:
                        # Independent array handles use copy-on-write. Keep
                        # this fallback only for a pass that can be soft-stopped.
                        return copy.deepcopy(cache), len(tokens)
                    entry["checkpoint"] = None
                    return cache, len(tokens)
                state["cache_note"] = "checkpoint %d, common %d of %d" % (
                    len(tokens), common_prefix(tokens, prompt), len(prompt))
            else:
                state["cache_note"] = "no checkpoint (live %s, cache %d MB)" % (
                    "kept" if live is not None else "none", state.get("last_cache_bytes", 0) // 1048576)
            state["prompt_cache"] = None
            return None, 0

        def prefill(cache, tokens, progress, automatic=None):
            import mlx.core as mx
            step = 128
            for start in range(0, len(tokens), step):
                if stop_requested.is_set():
                    raise InterruptedError("generation_stopped")
                state["model"](mx.array(tokens[start:start + step])[None], cache=cache)
                mx.eval([c.state for c in cache])
                if automatic is not None and "kv_bits" in automatic:
                    from mlx_lm.models.cache import KVCache
                    ordinary = [layer for layer in cache if type(layer) is KVCache]
                    dimensions = [value.shape[-1] for layer in ordinary for value in layer.state]
                    group = next((g for g in (64, 32) if dimensions and all(d % g == 0 for d in dimensions)), None)
                    if ordinary and group is None:
                        state.pop("automatic_attention_kv8", None)
                        for option in ("kv_bits", "kv_group_size", "quantized_kv_start"):
                            automatic.pop(option, None)
                        state["cache_note"] = "automatic KV8 unavailable for this cache geometry"
                    elif ordinary:
                        automatic["kv_group_size"] = group
                        for index, layer in enumerate(cache):
                            if type(layer) is KVCache:
                                cache[index] = layer.to_quantized(group_size=group, bits=8)
                    mx.eval([c.state for c in cache])
                progress(min(start + step, len(tokens)))
                if min(start + step, len(tokens)) % 512 == 0:
                    mx.clear_cache()

        def budget_processor(budget, prompt, opener):
            """Closes a reasoning block that exceeds `budget` tokens by writing the
            matching end tag for the model. Each opening tag must close with
            its own tag so alternate reasoning delimiters obey the budget."""
            import mlx.core as mx
            tokenizer = state["tokenizer"]
            vocabulary = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
            pairs = [("<think>", "</think>"), ("<ifm|think>", "</ifm|think>"),
                     ("<ifm|think_fast>", "</ifm|think_fast>"), ("<ifm|think_faster>", "</ifm|think_faster>"),
                     ("<|channel>", "<channel|>")]
            closers = {vocabulary[a]: vocabulary[b] for a, b in pairs if a in vocabulary and b in vocabulary}
            if not budget or not closers:
                return None
            closes = set(closers.values())
            note = list(tokenizer.encode("\n\nI have reasoned enough. Now I act on it.\n", add_special_tokens=False))
            tail = list(tokenizer.encode("\n\n", add_special_tokens=False))
            current = closers.get(vocabulary.get(opener)) if opener else None
            tracker = {"inside": current is not None, "close": current, "count": 0, "queue": None, "calls": 0}
            def process(tokens, logits):
                tracker["calls"] += 1
                if tracker["calls"] > 1 and tokens.size:
                    last = int(tokens[-1].item())
                    if tracker["queue"] is None:
                        if last in closers:
                            tracker["inside"], tracker["close"], tracker["count"] = True, closers[last], 0
                        elif last in closes:
                            tracker["inside"] = False
                        elif tracker["inside"]:
                            tracker["count"] += 1
                    if tracker["inside"] and tracker["queue"] is None and tracker["count"] >= budget:
                        tracker["queue"] = note + [tracker["close"]] + tail
                queue = tracker["queue"]
                if queue:
                    token = queue.pop(0)
                    if not queue:
                        tracker["queue"], tracker["inside"] = [], False
                    masked = mx.full(logits.shape, -1e9, dtype=logits.dtype)
                    masked[..., token] = 0
                    return masked
                return logits
            return process

        def interrupted_cache_entry(key, prompt, generated, prompt_cache, checkpoint, prior_checkpoint, stopped):
            from mlx_lm.models.cache import can_trim_prompt_cache
            entry = {"key": key, "tokens": list(prompt) + generated, "live": None, "checkpoint": checkpoint}
            soft = stopped and preserve_checkpoint_requested.is_set()
            if (not stopped or soft) and can_trim_prompt_cache(prompt_cache):
                offsets = [c.offset for c in prompt_cache if hasattr(c, "offset")]
                if offsets and all(n == offsets[0] for n in offsets) and 0 < offsets[0] <= len(entry["tokens"]):
                    entry["tokens"] = entry["tokens"][:offsets[0]]
                    entry["live"] = prompt_cache
            if soft and entry["checkpoint"] is None:
                entry["checkpoint"] = prior_checkpoint
            return entry
        def new_cycle_detector():
            from collections import deque
            return {"units": deque(maxlen=9216), "total": 0}

        def consume_cycle(detector, token, raw_end):
            detector["units"].append((token, raw_end))
            detector["total"] += 1
            if detector["total"] % 32 or len(detector["units"]) < 256:
                return None
            units = list(detector["units"])
            values = [item[0] for item in reversed(units)]
            size = len(values)
            z = [0] * size
            left = right = 0
            for index in range(1, size):
                if index <= right:
                    z[index] = min(right - index + 1, z[index - left])
                while index + z[index] < size and values[z[index]] == values[index + z[index]]:
                    z[index] += 1
                if index + z[index] - 1 > right:
                    left, right = index, index + z[index] - 1
            for period in range(1, min(512, size - 1) + 1):
                length = period + z[period]
                short_loop = period <= 8 and length >= 256
                long_loop = detector["total"] % 128 == 0 and length >= 3072 and length // period >= 16
                if short_loop or long_loop:
                    return {"detector": "exact", "period": period, "cycles": length // period,
                        "units_cut": length - period, "unit": "tokens", "cut_byte": units[size - length + period - 1][1]}
            return None

        def new_repetition_zone():
            return {"pending": "", "zone": "answer", "close": None, "quote": False,
                    "escape": False, "fence": None, "tail": "", "prose": True}

        def consume_repetition_zone(tracker, text):
            openings = ("<think>", "<analysis>", "<reasoning>", "[THINK]", "<ifm|think>",
                "<ifm|think_fast>", "<ifm|think_faster>", "<|channel>thought", "<|channel|>analysis",
                "<|meta_sep|>analysis<|im_sep|>", "<|meta_sep|>analysis<|message|>")
            closings = ("</think>", "</analysis>", "</reasoning>", "[/THINK]", "</ifm|think>",
                "</ifm|think_fast>", "</ifm|think_faster>", "<channel|>", "<|channel>final", "<|meta_sep|>final", "<|im_end|>", "<|end|>")
            tools = (("<tool_call>", "</tool_call>"), ("<llmini_tool_call>", "</llmini_tool_call>"),
                ("<llmmini_tool_calls>", "</llmmini_tool_calls>"), ("<function=", "</function>"),
                ("<function name=", "</function>"), ("<atem:function_calls>", "</atem:function_calls>"),
                ("<ifm|tool_call>", "</ifm|tool_call>"), ("<ifm|tool_calls>", "</ifm|tool_calls>"),
                ("<|tool_call>", "<tool_call|>"), ("<start_function_call>", "<end_function_call>"),
                ("<minimax:tool_call>", "</minimax:tool_call>"), ("<longcat_tool_call>", "</longcat_tool_call>"),
                ("<|tool_call_start|>", "<|tool_call_end|>"), ("<|tool_call_begin|>", "<|tool_call_end|>"),
                ("<|tool_calls_section_begin|>", "<|tool_calls_section_end|>"), ("[TOOL_CALLS]", "<|im_end|>"))
            tracker["pending"] += text
            while tracker["pending"]:
                pending = tracker["pending"]
                char = pending[0]
                if tracker["zone"] == "tool_arguments" and tracker["quote"]:
                    if tracker["escape"]: tracker["escape"] = False
                    elif char == "\\": tracker["escape"] = True
                    elif char == '"': tracker["quote"] = False
                    tracker["pending"] = pending[1:]
                    continue
                if tracker["zone"] == "tool_arguments" and char == '"':
                    tracker["quote"] = True
                    tracker["pending"] = pending[1:]
                    continue
                if tracker["zone"] == "reasoning":
                    candidates = closings
                elif tracker["zone"] == "tool_arguments":
                    candidates = (tracker["close"],)
                elif tracker["fence"]:
                    candidates = (tracker["fence"],)
                else:
                    candidates = openings + closings + tuple(a for a, b in tools) + ("```", "~~~")
                match = next((tag for tag in candidates if pending.startswith(tag)), None)
                if match:
                    tracker["pending"] = pending[len(match):]
                    if tracker["fence"]: tracker["fence"] = None
                    elif match in ("```", "~~~"): tracker["fence"] = match
                    elif match in openings: tracker["zone"] = "reasoning"
                    elif match in closings or match == tracker["close"]:
                        tracker["zone"], tracker["close"], tracker["prose"] = "answer", None, False
                    else:
                        tracker["zone"], tracker["close"], tracker["prose"] = "tool_arguments", dict(tools)[match], False
                    continue
                if any(tag.startswith(pending) for tag in candidates): break
                tracker["pending"] = pending[1:]
            return tracker["zone"]

        def new_prose_detector():
            return {"tail": [], "ends": [], "until": 256, "fence": None, "marker": None,
                    "markers": 0, "raw_end": 0, "lexical": new_repetition_zone()}

        def consume_prose(detector, text):
            for char in text:
                detector["raw_end"] += len(char.encode("utf-8"))
                consume_repetition_zone(detector["lexical"], char)
                if not detector["lexical"]["prose"]:
                    continue
                if char in "`~":
                    detector["markers"] = detector["markers"] + 1 if detector["marker"] == char else 1
                    detector["marker"] = char
                    if detector["markers"] == 3:
                        detector["fence"] = None if detector["fence"] == char else char
                    detector["tail"].clear(); detector["ends"].clear()
                    continue
                detector["markers"] = 0; detector["marker"] = None
                if detector["fence"] is not None:
                    continue
                if char in "{}[]|/\\_=<>;:+*−─━":
                    detector["tail"].clear(); detector["ends"].clear()
                    continue
                detector["tail"].append(char); detector["ends"].append(detector["raw_end"])
                detector["until"] -= 1
                if detector["until"]:
                    continue
                detector["until"] = 256
                del detector["tail"][:-8192]; del detector["ends"][:-8192]
                tail = detector["tail"]
                for width in range(512, min(1024, len(tail) // 8) + 1):
                    start = len(tail) - width * 8
                    last = tail[-width:]
                    if any(tail[start + offset * width:start + (offset + 1) * width] != last for offset in range(7)):
                        continue
                    witness = "".join(last)
                    if (sum(c.isalpha() for c in last) < width // 2 or not any(c in witness for c in ".!?")
                            or len(witness.split()) < 40 or "  " in witness
                            or any(line and not line[0].isalpha() and not line[0].isspace() for line in witness.split("\n"))):
                        continue
                    while start > 0 and tail[start - 1] == tail[start - 1 + width]:
                        start -= 1
                    length = len(tail) - start
                    return {"detector": "prose", "period": width, "cycles": length // width,
                        "units_cut": length - width, "unit": "characters",
                        "cut_byte": detector["ends"][start + width - 1]}
            return None

        def repetition_zone(text):
            # Same incremental vocabulary as the producer; quoted tool payload
            # and fenced examples never change the current channel.
            tracker = new_repetition_zone()
            for char in text: consume_repetition_zone(tracker, char)
            return tracker["zone"]

        def op_generate(request):
            result = None
            try:
                result = generate_pass(request)
                return result
            finally:
                if result is not None:
                    entry = state.get("prompt_cache") or {}
                    checkpoint = entry.get("checkpoint")
                    if entry.get("live") is not None:
                        receipt = {"kind": "external_evaluated_prefix", "tokens": len(entry.get("tokens", []))}
                    elif checkpoint is not None:
                        receipt = {"kind": "external_checkpoint", "tokens": len(checkpoint[0])}
                    else:
                        receipt = {"kind": "discarded_or_unmeasured", "tokens": None}
                    allowed = {"external_evaluated_prefix", "external_checkpoint", "discarded", "discarded_or_unmeasured"}
                    if (not isinstance(receipt, dict) or type(receipt.get("kind")) is not str or receipt.get("kind") not in allowed
                            or (receipt.get("tokens") is not None and
                                (type(receipt.get("tokens")) is not int or receipt["tokens"] < 0))
                            or "tokens" not in receipt):
                        receipt = {"kind": "unmeasured", "tokens": None}
                    result["cache_retention"] = receipt["kind"]
                    result["retained_prefix_tokens"] = receipt["tokens"]

        def generate_pass(request):
            import copy
            import mlx.core as mx
            from mlx_lm import stream_generate
            from mlx_lm.models.cache import make_prompt_cache, can_trim_prompt_cache
            from mlx_lm.sample_utils import make_sampler, make_logits_processors
            pass_started = time.time()
            prompt = prepare_prompt(request)
            cache_break_at = None
            if request.get("generation_metrics") is True:
                scope = (state["path"], request.get("metrics_run_id"))
                previous = state.get("inspection_prompt")
                if previous is not None and previous[0] == scope:
                    common = common_prefix(previous[1], prompt)
                    if common < len(previous[1]):
                        cache_break_at = common
                state["inspection_prompt"] = (scope, list(prompt))
            else:
                state.pop("inspection_prompt", None)
            # Read the actual rendered suffix, not a guess from model metadata.
            # IFM templates pre-open reasoning even at their lowest effort.
            suffix = state["tokenizer"].decode(prompt[-64:]).rstrip()
            reasoning_prefix = "<think>" if any(suffix.endswith(tag) for tag in (
                "<think>", "<ifm|think>", "<ifm|think_fast>", "<ifm|think_faster>")) else ""
            opener = next((tag for tag in ("<think>", "<ifm|think>", "<ifm|think_fast>", "<ifm|think_faster>")
                           if suffix.endswith(tag)), None)
            maximum = int(request.get("max_tokens", 256))
            if len(prompt) + maximum > int(request.get("context_limit", 32768)):
                return {"ok": False, "error": "context_limit"}
            options = request.get("sampling", {})
            if "seed" in options:
                mx.random.seed(options["seed"])
            sampler = make_sampler(temp=options.get("temperature", 0.6),
                top_p=options.get("top_p", 1.0), top_k=options.get("top_k", 0),
                min_p=options.get("min_p", 0.0))
            penalties = {key: options[key] for key in (
                "repetition_penalty", "repetition_context_size", "presence_penalty",
                "presence_context_size", "frequency_penalty", "frequency_context_size") if key in options}
            cache = {key: options[key] for key in (
                "max_kv_size", "kv_bits", "kv_group_size", "quantized_kv_start") if key in options}
            automatic_active = state.get("automatic_attention_kv8", False) and "kv_bits" not in cache
            if automatic_active:
                cache.update(kv_bits=8, kv_group_size=64, quantized_kv_start=0)
            processors = make_logits_processors(**penalties)
            budget = budget_processor(int(request.get("reasoning_budget") or 0), prompt, opener)
            if budget:
                processors = list(processors or []) + [budget]
            # Quantized caches are rebuilt every step, as before.
            reuses = "kv_bits" not in cache or automatic_active
            key = (state["path"], cache.get("max_kv_size"))
            if automatic_active:
                key += (cache.get("kv_bits"), cache.get("kv_group_size"), cache.get("quantized_kv_start"))
            epoch = requested_cache_epoch(request)
            if epoch is not None: key += ("cache_epoch", epoch)
            if state.get("generation_cache_epoch") != epoch:
                state.pop("prompt_cache", None)
                state.pop("suspended_agent_cache", None)
            state["generation_cache_epoch"] = epoch
            # Retire incompatible references before allocating a fresh cache.
            # Never reset an adapter or model to invalidate a sampling session.
            if state.get("prompt_cache") is not None and state["prompt_cache"]["key"] != key:
                state.pop("prompt_cache", None)
            prior_entry = state.get("prompt_cache") if reuses else None
            prior_checkpoint = prior_entry.get("checkpoint") if prior_entry and prior_entry["key"] == key else None
            if prior_checkpoint is not None and not (0 < len(prior_checkpoint[0]) < len(prompt)
                    and prompt[:len(prior_checkpoint[0])] == prior_checkpoint[0]):
                prior_checkpoint = None
            prior_entry = None
            prompt_cache, reused = reusable_cache(prompt, key,
                interruptible=request.get("interruptible_pass") is True) if reuses else (None, 0)
            if prompt_cache is None and reuses:
                prompt_cache = make_prompt_cache(state["model"], max_kv_size=cache.get("max_kv_size"))
            # The conversation without its answer prompt is what the next step
            # starts with; a recurrent cache is copied there.
            stable = len(prompt) - 1
            if reuses:
                try:
                    stable = min(stable, common_prefix(prompt, prepare_prompt(request, generation=False)))
                except Exception:
                    stable = len(prompt) - 1
            started, count, stopped, last, sequence = time.time(), 0, False, None, 0
            if request.get("generation_metrics") is True:
                reply(id=request["id"], event="prepared_metrics", prompt_tokens=len(prompt), reused_tokens=reused,
                      cache_break_at_token=cache_break_at, context_measurement={"pending": True})
            first_token_at = None
            measured_decode_seconds = 0.0
            measured_token_index = 0
            harmony_protocol = codec_id(state) == 'harmony-v1'
            generation_tokenizer = codec_harmony_generation_tokenizer(state["tokenizer"]) if harmony_protocol else state["tokenizer"]
            harmony_finish = None
            raw_output = ""
            raw_output_bytes = sent_output_bytes = 0
            repetition = None
            cycle_detector = new_cycle_detector() if request.get("detect_repetition") is True else None
            prose_detector = new_prose_detector() if cycle_detector is not None else None
            generated = []
            checkpoint = None
            # Cache hits are already processed; both prefill paths count only
            # this pass's remaining tokens, after their existing evaluation.
            prefill_total, prefill_offset = len(prompt) - reused, 0
            progress_time, progress_percent = None, -1
            prefill_pool_cleared = 0
            def report_prefill(processed):
                nonlocal progress_time, progress_percent
                if request.get("prompt_progress") is not True or prefill_total <= 0:
                    return
                if not 0 <= processed <= prefill_total:
                    return
                percent, now = processed * 100 // prefill_total, time.monotonic()
                if percent <= progress_percent:
                    return
                if processed < prefill_total and progress_time is not None and now - progress_time < 0.25:
                    return
                progress_time, progress_percent = now, percent
                reply(id=request["id"], event="prompt_progress", processed_tokens=processed,
                      prompt_tokens=prefill_total)
            def prefill_progress(processed, _total):
                nonlocal prefill_pool_cleared
                if stop_requested.is_set():
                    raise InterruptedError("generation_stopped")
                if processed - prefill_pool_cleared >= 512:
                    mx.clear_cache()
                    prefill_pool_cleared = processed
                report_prefill(prefill_offset + processed)
            try:
                report_prefill(0)
                if reuses:
                    if stable > reused:
                        prefill(prompt_cache, prompt[reused:stable], report_prefill, cache if automatic_active else None)
                    else:
                        stable = reused
                    if not can_trim_prompt_cache(prompt_cache) and stable > 0:
                        size = sum(getattr(c, "nbytes", 0) for c in prompt_cache)
                        state["last_cache_bytes"] = size
                        if size <= CHECKPOINT_BYTES:
                            # Release the old snapshot only when its fully
                            # evaluated replacement fits the existing budget.
                            prior_checkpoint = None
                            if state.get("prompt_cache") is not None: state["prompt_cache"]["checkpoint"] = None
                            checkpoint = (list(prompt[:stable]), copy.deepcopy(prompt_cache))
                    rest = prompt[stable:]
                    prefill_offset = stable - reused
                    generator = stream_generate(state["model"], generation_tokenizer, prompt=rest,
                        max_tokens=maximum, sampler=sampler, logits_processors=processors,
                        prompt_cache=prompt_cache, prefill_step_size=128,
                        prompt_progress_callback=prefill_progress,
                        **{k: v for k, v in cache.items() if k != "max_kv_size"})
                else:
                    generator = stream_generate(state["model"], generation_tokenizer, prompt=prompt,
                        max_tokens=maximum, sampler=sampler, logits_processors=processors,
                        prefill_step_size=256, prompt_progress_callback=prefill_progress, **cache)
                try:
                    for chunk in generator:
                        if first_token_at is None:
                            first_token_at = time.time()
                            mx.clear_cache()
                        last = chunk
                        generated.append(chunk.token)
                        if stop_requested.is_set():
                            stopped = True
                            break
                        # Runtime responses also include a final detokenizer flush
                        # and may carry EOS. Count actual newly emitted model tokens.
                        token_index = int(chunk.generation_tokens)
                        token_id = int(chunk.token)
                        eos_ids = getattr(state["tokenizer"], "eos_token_ids", None)
                        if eos_ids is None:
                            eos_ids = {getattr(state["tokenizer"], "eos_token_id", None)}
                        protocol_piece = state["tokenizer"].decode([token_id], skip_special_tokens=False) if harmony_protocol else ""
                        harmony_terminal = harmony_protocol and codec_harmony_terminal(raw_output, protocol_piece)
                        counts_as_token = token_index > measured_token_index and (not harmony_terminal if harmony_protocol else token_id not in eos_ids)
                        measured_token_index = max(measured_token_index, token_index)
                        decoded_token = state["tokenizer"].decode([token_id], skip_special_tokens=False) if counts_as_token else None
                        if counts_as_token:
                            count += 1
                            if count % 512 == 0:
                                mx.clear_cache()
                        raw_piece = reasoning_prefix + chunk.text
                        if harmony_terminal and not raw_piece.endswith(protocol_piece): raw_piece += protocol_piece
                        raw_output += raw_piece
                        raw_output_bytes += len(raw_piece.encode("utf-8"))
                        if cycle_detector is not None:
                            repetition = consume_prose(prose_detector, raw_piece)
                            if repetition is None and counts_as_token:
                                repetition = consume_cycle(cycle_detector, token_id, raw_output_bytes)
                            if repetition is not None:
                                raw_output = raw_output.encode("utf-8")[:repetition["cut_byte"]].decode("utf-8")
                                repetition["zone"] = repetition_zone(raw_output)
                                # A large first chunk may contain the first cycle.
                                # Emit just its missing prefix before the terminal.
                                if repetition["cut_byte"] > sent_output_bytes:
                                    delta = raw_output.encode("utf-8")[sent_output_bytes:].decode("utf-8")
                                    for offset in range(0, len(delta), 8192):
                                        reply(id=request["id"], event="token", text=delta[offset:offset + 8192],
                                              sequence=sequence, token_seconds=0, counts_as_token=False)
                                        sequence += 1
                                preserve_checkpoint_requested.set(); stopped = True
                                break
                        cumulative = (chunk.generation_tokens / chunk.generation_tps) if chunk.generation_tps else measured_decode_seconds
                        token_seconds = max(0.0, cumulative - measured_decode_seconds)
                        measured_decode_seconds = max(measured_decode_seconds, cumulative)
                        reply(id=request["id"], event="token", text=raw_piece, sequence=sequence,
                              output_protocol=('harmony-v1' if harmony_protocol and sequence == 0 else None),
                              token_seconds=token_seconds, reasoning_prefix=(suffix if sequence == 0 else None),
                              decoded_token=decoded_token, counts_as_token=counts_as_token)
                        sequence += 1
                        sent_output_bytes = raw_output_bytes
                        reasoning_prefix = ""
                        if harmony_terminal:
                            harmony_finish = "stop"
                            break
                finally:
                    generator.close()
                    mx.synchronize()
            except InterruptedError:
                stopped = True
            except Exception:
                state["prompt_cache"] = None
                raise
            if reuses:
                state["prompt_cache"] = interrupted_cache_entry(key, prompt, generated, prompt_cache, checkpoint, prior_checkpoint, stopped)
            decoded = None
            wire = request.get("prompt")
            if wire and wire.get("version") == 3 and not stopped:
                try:
                    decoded = codec_response(raw_output, wire, state, harmony_finish or (last.finish_reason if last else None))
                except (ValueError, SyntaxError):
                    # The generation is over; an unreadable answer goes back to the
                    # app as text, which asks the model again. Failing the request
                    # made the app shut the worker down with its model.
                    decoded = {"version": 3, "codec": "unreadable", "functions": [], "visible": codec_safe_visible(raw_output, state),
                               "rawSHA256": hashlib.sha256(raw_output.encode()).hexdigest()}
            # If Stop interrupts prefill, report the elapsed partial prefill
            # including its joined cleanup, rather than claiming it took zero.
            prompt_seconds = max(0.0, (first_token_at if first_token_at is not None else time.time()) - started)
            generate_seconds = measured_decode_seconds
            total_seconds = time.time() - pass_started
            cache_note = state.pop("cache_note", None)
            return {"ok": True, "event": "done", "codec_response": decoded,
                    "codec_prefix_response": codec_interrupted_prefix(raw_output, wire, state) if wire and stopped else None,
                    "tokens": count, "stopped": stopped, "repetition": repetition,
                    "prompt_tokens": len(prompt), "reused_tokens": reused, "sequence": sequence,
                    "cache_note": cache_note,
                    "prompt_seconds": prompt_seconds,
                    "generate_seconds": generate_seconds,
                    "finish_reason": harmony_finish or (last.finish_reason if last else None),
                    "seconds": round(total_seconds, 3)}

        def op_suspend_agent(request):
            # Move the generic parent's cache aside, rather than copying it or
            # letting the fresh child trim it to its unrelated system prompt.
            entry = state.pop("prompt_cache", None)
            size = 0
            if entry:
                size += sum(getattr(c, "nbytes", 0) for c in (entry.get("live") or []))
                checkpoint = entry.get("checkpoint")
                if checkpoint:
                    size += sum(getattr(c, "nbytes", 0) for c in checkpoint[1])
            retained = bool(entry and size > 0 and size <= int(request.get("maximum_bytes", 0)))
            state["suspended_agent_cache"] = entry if retained else None
            return {"ok": True, "reused_tokens": 1 if retained else 0,
                    "prompt_tokens": len(entry.get("tokens", [])) if entry else 0}

        def op_resume_agent(_request):
            entry = state.pop("suspended_agent_cache", None)
            state["prompt_cache"] = entry
            import gc, mlx.core as mx
            gc.collect(); mx.clear_cache()
            return {"ok": True, "reused_tokens": 1 if entry else 0}

        def op_memory_status(_request):
            import mlx.core as mx, resource
            return {"ok": True, "allocator_active_bytes": int(mx.get_active_memory()),
                    "allocator_cache_bytes": int(mx.get_cache_memory()),
                    "process_peak_resident_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)}

        def op_recover_memory(request):
            # Inspect fresh empty cache types, never a failed live cache. Only
            # ordinary attention uses the existing audited quantized path;
            # recurrent/custom adapter state remains unsupported here.
            op_reset_session(request)
            if request.get("allow_automatic_8_bit") is True:
                from mlx_lm.models.cache import make_prompt_cache, KVCache
                model = state.get("model")
                if model is not None:
                    fresh = make_prompt_cache(model)
                    if fresh and all(type(layer) is KVCache and callable(getattr(layer, "to_quantized", None)) for layer in fresh):
                        state["automatic_attention_kv8"] = True
                        return {"ok": True, "cache_note": "automatic attention KV8; saved history will be re-prefilled"}
            return {"ok": True, "cache_note": "automatic KV8 unavailable for this cache; saved history will be re-prefilled"}

        def op_reset_session(_request):
            state.pop("generation_cache_epoch", None)
            # The live cache owns the recurrent checkpoint as well as token IDs.
            state.pop("prompt_cache", None)
            state.pop("suspended_agent_cache", None)
            state.pop("cache_note", None)
            state.pop("last_cache_bytes", None)
            state.pop("rendered_prompts", None)
            state.pop("inspection_prompt", None)
            state.pop("automatic_attention_kv8", None)
            adapter = state.get("adapter")
            if hasattr(adapter, "reset_session"):
                adapter.reset_session()
            import gc, mlx.core as mx
            gc.collect(); mx.clear_cache()
            return {"ok": True}

        def op_unload(_request):
            state.pop("generation_cache_epoch", None)
            state.pop("automatic_attention_kv8", None)
            state.pop("inspection_prompt", None)
            state.pop("suspended_agent_cache", None)
            adapter = state.pop("adapter", None)
            try:
                if hasattr(adapter, "unload"):
                    adapter.unload()
            finally:
                state.update(model=None, tokenizer=None, path=None, prompt_cache=None)
                state.pop("rendered_prompts", None)
                import gc, mlx.core as mx
                gc.collect(); mx.clear_cache()
            return {"ok": True}

        # CODEC_REGISTRY

        OPS = {"load": op_load, "count": op_count, "count_text": op_count_text, "generate": op_generate,
               "suspend_agent": op_suspend_agent, "resume_agent": op_resume_agent,
               "reset_session": op_reset_session, "recover_memory": op_recover_memory, "memory_status": op_memory_status, "unload": op_unload}

        reply(event="ready")
        while True:
            request = inbox.get()
            if request is None:
                break
            if request.get("op") == "shutdown":
                reply(id=request.get("id"), ok=True, event="shutdown"); break
            handler = OPS.get(request.get("op"))
            if handler is None:
                reply(id=request.get("id"), ok=False, error="unknown_op"); continue
            try:
                if request.get("op") == "generate": diagnostic_cancel_requested.clear()
                result = handler(request)
                reply(id=request.get("id"), **result)
                if request.get("op") == "generate" and request.get("generation_metrics") is True and result.get("event") == "done":
                    try: measurement = terminal_context_measurement(request, result)
                    except Exception: measurement = None
                    reply(id=request.get("id"), event="context_measurement", context_measurement=measurement)
            except Exception as error:
                detail = str(error)
                memory_error = ("kiogpucommandbuffercallbackerroroutofmemory" in detail.lower()
                    or "mtlcommandbuffererroroutofmemory" in detail.lower()
                    or ("metal" in detail.lower() and "out of memory" in detail.lower()))
                if memory_error:
                    # Failed kernels may have changed any live cache leaf.
                    state.pop("prompt_cache", None)
                    state.pop("suspended_agent_cache", None)
                    import gc, mlx.core as mx
                    gc.collect(); mx.clear_cache()
                reply(id=request.get("id"), ok=False,
                      error="metal_out_of_memory" if memory_error else type(error).__name__, detail=detail[:500])
        """#.replacingOccurrences(of: "# CODEC_REGISTRY", with: ExternalAgentProtocol.codecProgram)
}

extension ExternalMLXEngine {
    struct LoadedPackage: Equatable, Sendable {
        let architecture: String
        let seconds: Double
        /// True when the package carried its own model code and the owner had
        /// confirmed that exact package.
        let executedCustomCode: Bool
    }

    enum Event: Equatable, Sendable {
        case token(String)
        case finished(tokens: Int, seconds: Double, stopped: Bool)
    }

    enum SessionError: Error, Equatable, Sendable, LocalizedError {
        case notInstalled
        case launchFailed(String)
        /// The package builds itself from code shipped beside the weights and
        /// the owner has not confirmed this package.
        case customCodeNotConfirmed(String)
        case engine(code: String, detail: String)
        case closed
        var errorDescription: String? {
            switch self {
            case .notInstalled: String(localized: "The MLX engine could not be started.")
            case .launchFailed(let reason): reason
            case .customCodeNotConfirmed(let file): String(localized: "This package runs only through its own code file \(file).")
            case .engine(let code, let detail): "\(code): \(detail)"
            case .closed: String(localized: "The MLX engine could not be started.")
            }
        }
    }

    /// One long-lived engine process. Requests carry an id and answers come back
    /// on the same id, so a generation streams while a stop is still accepted.
    actor Session {
        private let process: Process
        private let exit: FoundationProcessExit
        private let launchIdentity: MCPProcessTree.Identity?
        private let launchLeadsGroup: Bool
        nonisolated let processIdentifier: Int32
        private let requests: FileHandle
        private let io: SessionIO
        private let launch: TerminalBackgroundProcesses.Launch
        private var shutdownTask: Task<Void, Never>?
        private var transportDiagnostic = ""
        private var pending: [Int: CheckedContinuation<WorkerMessage, Error>] = [:]
        private var tokens: AsyncThrowingStream<Generation, Error>.Continuation?
        private var generationID: Int?
        private var promptProgress: PromptProcessingProgress?
        private var generationProgress: GenerationProgress?
        private var stoppedPassCapture: AgentStoppedPassCapture?
        private var generationInspection: ContextInspectionPass?
        private final class PendingContextMeasurement {
            let requestID: Int
            weak var recorder: ContextInspectionRecorder?
            let passID: UUID
            let tokens: Int
            init(requestID: Int, pass: ContextInspectionPass, tokens: Int) {
                self.requestID = requestID; recorder = pass.recorder; passID = pass.id; self.tokens = tokens
            }
        }
        private var pendingContextMeasurement: PendingContextMeasurement?
        private var expectsContextMeasurement = false
        private var generationWallClock: AgentPassWallClock?
        private var promptWallSpan: AgentPassWallClock.Span?
        private var decodeWallSpan: AgentPassWallClock.Span?
        private var measuredSegment = ReasoningSegmentTracker(renderedSuffix: "")
        private var progressTokenLimit = 0
        private var outputNormalizer = OutputNormalizer()
        private var agentPrompt: ExternalAgentProtocol.Prompt?
        private var agentOutput = ""
        private var agentDisplayed = ""
        private var agentSequence = 0
        private var agentPreviousToken: String?
        private let sessionIdentity = UUID().uuidString
        private var runsIsolatedAgent = false
        private let protocolTrace: RawProtocolTrace
        private var stopWasRequested = false
        private var agentPassCapture: AgentPassCapture?
        nonisolated let metricsID = UUID()
        /// Prompt and cache-reused tokens of the last finished generation.
        private(set) var lastReuse: (prompt: Int, reused: Int, note: String?)?
        /// The current generation's own counts and prefill, set only when it
        /// finished unstopped. A value the worker did not send stays nil.
        private(set) var lastGenerationCost: (promptTokens: Int?, reusedTokens: Int?, prefillSeconds: Double?)?
        private var nextID = 1
        private var closed = false
        private var closing = false

        static func start(in layout: Layout, manager: FileManager = .default,
                          protocolTrace: RawProtocolTrace = .shared) throws -> Session {
            guard layout.validatedInterpreter(manager) != nil else { throw SessionError.notInstalled }
            let process = Process()
            let exit = FoundationProcessExit()
            process.terminationHandler = { _ in exit.signal() }
            process.executableURL = layout.interpreter
            try layout.adapter?.revalidate()
            process.arguments = ["-c", ExternalMLXEngine.workerProgram]
                + (layout.adapter.map { [$0.directory.path, $0.digest] } ?? [])
            let input = Pipe(), output = Pipe(), errors = Pipe()
            // A worker may exit between liveness inspection and a Stop or
            // shutdown write. Keep EPIPE local to this pipe; it must never
            // deliver SIGPIPE to the macOS application.
            guard Darwin.fcntl(input.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1) == 0 else {
                throw SessionError.launchFailed(String(cString: strerror(errno)))
            }
            process.standardInput = input
            process.standardOutput = output
            process.standardError = errors
            process.environment = ["PATH": "/usr/bin:/bin", "HOME": NSHomeDirectory(),
                                   "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
                                   "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"]
            let registry = TerminalBackgroundProcesses.shared
            let launch = try registry.beginLaunch(role: .helper)
            process.environment?[launch.environmentEntry.0] = launch.environmentEntry.1
            var started = false
            do {
                try OwnedProcessLaunchGate.prepare(process)
                try registry.launch(launch) { try process.run() }
                started = true
                guard registry.observeLaunchRoot(launch, pid: process.processIdentifier) else { throw GitChildControl.CleanupFailure() }
            }
            catch {
                if started { _ = registry.terminateLaunch(launch); _ = exit.wait(seconds: 2) }
                else { exit.signal() }
                for pipe in [input, output, errors] {
                    try? pipe.fileHandleForReading.close(); try? pipe.fileHandleForWriting.close()
                }
                _ = registry.terminateLaunch(launch); registry.finishLaunch(launch)
                throw SessionError.launchFailed(error.localizedDescription)
            }
            registry.observeLaunchRoot(launch, pid: process.processIdentifier)
            try? input.fileHandleForReading.close()
            try? output.fileHandleForWriting.close()
            try? errors.fileHandleForWriting.close()
            let identity = MCPProcessTree.identity(of: process.processIdentifier)
            let leadsGroup = identity.map(MCPProcessTree.leadsOwnProcessGroup) ?? false
            do { try registry.launch(launch) { try OwnedProcessLaunchGate.release(to: input.fileHandleForWriting) } }
            catch {
                for pipe in [input, output, errors] {
                    try? pipe.fileHandleForReading.close(); try? pipe.fileHandleForWriting.close()
                }
                _ = registry.terminateLaunch(launch); _ = exit.wait(seconds: 2)
                registry.finishLaunch(launch)
                throw SessionError.launchFailed(error.localizedDescription)
            }
            let lines = WorkerMessage.LineReader(output.fileHandleForReading)
            let errorReader = Task.detached { readBounded(errors.fileHandleForReading, limit: maximumProbeBytes) }
            let io = SessionIO(lines: lines, errors: errorReader, input: input.fileHandleForWriting)
            let session = Session(process: process, requests: input.fileHandleForWriting,
                                  launch: launch, identity: identity, leadsGroup: leadsGroup,
                                  io: io, exit: exit, protocolTrace: protocolTrace)
            let reader = Task.detached { [weak session] in
                for await line in lines.stream {
                    guard let session else { break }
                    await session.receive(line)
                }
                lines.cancel()
                await lines.join()
                errorReader.cancel()
                let diagnostics = await errorReader.value
                await session?.transportEnded(detail: String(decoding: diagnostics.suffix(2048), as: UTF8.self))
            }
            io.install(reader)
            return session
        }

        private init(process: Process, requests: FileHandle, launch: TerminalBackgroundProcesses.Launch,
                     identity: MCPProcessTree.Identity?, leadsGroup: Bool, io: SessionIO, exit: FoundationProcessExit, protocolTrace: RawProtocolTrace = .shared) {
            self.protocolTrace = protocolTrace
            self.exit = exit
            self.process = process
            self.processIdentifier = process.processIdentifier
            self.launchIdentity = identity
            self.launchLeadsGroup = leadsGroup
            self.requests = requests
            self.launch = launch
            self.io = io
        }

        private func transportEnded(detail: String) {
            if !detail.isEmpty { transportDiagnostic = detail }
            // The reader must return before its sibling can join SessionIO.
            // Pending callers receive failure only after that cleanup boundary.
            if !closing { Task { await shutdown(reason: detail.isEmpty ? "worker transport closed" : detail) } }
        }

        /// Installed synchronously before publishing Session; cancellation and
        /// every concurrent shutdown caller join these exact reader tasks.
        private final class SessionIO: @unchecked Sendable {
            let lines: WorkerMessage.LineReader
            let errors: Task<Data, Never>
            let writer: SessionWriter
            private let lock = NSLock()
            private var reader: Task<Void, Never>?
            private var cancelled = false
            private var installWaiters: [CheckedContinuation<Task<Void, Never>, Never>] = []
            init(lines: WorkerMessage.LineReader, errors: Task<Data, Never>, input: FileHandle) {
                self.lines = lines; self.errors = errors; self.writer = SessionWriter(input)
            }
            func install(_ task: Task<Void, Never>) {
                let waiters = lock.withLock {
                    reader = task
                    if cancelled { task.cancel() }
                    let result = installWaiters; installWaiters.removeAll(); return result
                }
                for waiter in waiters { waiter.resume(returning: task) }
            }
            func cancel() {
                writer.cancel(); lines.cancel(); errors.cancel()
                lock.withLock { cancelled = true; reader?.cancel() }
            }
            func join() async {
                let task = await withCheckedContinuation { continuation in
                    lock.withLock {
                        if let reader { continuation.resume(returning: reader) }
                        else { installWaiters.append(continuation) }
                    }
                }
                await writer.join(); await lines.join(); _ = await errors.value
                await task.value
            }
        }

        /// One queue owns stdin and frame order. The Session actor never waits
        /// inside write(2), so Stop can cancel a worker that stopped reading.
        private final class SessionWriter: @unchecked Sendable {
            private let input: FileHandle
            private let queue = DispatchQueue(label: "io.github.abgitdev.llmmini.external.stdin", qos: .utility)
            private let lock = NSLock()
            private let finished = DispatchGroup()
            private var cancelled = false
            private var queuedBytes = 0
            private var queuedDiagnosticBytes = 0
            var hasPendingWrites: Bool { lock.withLock { queuedBytes > 0 } }
            var hasPendingRequestWrites: Bool { lock.withLock { queuedBytes > queuedDiagnosticBytes } }
            init(_ input: FileHandle) { self.input = input; finished.enter() }
            func enqueue(_ data: Data, diagnostic: Bool, beforeWrite: (@Sendable () -> Void)?,
                         failure: @escaping @Sendable (Error) -> Void) throws {
                try lock.withLock {
                    guard !cancelled else { throw SessionError.closed }
                    guard data.count <= 16 * 1024 * 1024 - queuedBytes else {
                        throw SessionError.engine(code: "request_queue_full", detail: "")
                    }
                    queuedBytes += data.count
                    if diagnostic { queuedDiagnosticBytes += data.count }
                    queue.async { [self] in
                        defer {
                            lock.withLock {
                                queuedBytes -= data.count
                                if diagnostic { queuedDiagnosticBytes -= data.count }
                            }
                        }
                        beforeWrite?()
                        do { try drain(data) }
                        catch {
                            let report = !lock.withLock { cancelled }
                            cancel()
                            if report { failure(error) }
                        }
                    }
                }
            }
            private func drain(_ data: Data) throws {
                let fd = input.fileDescriptor, flags = fcntl(input.fileDescriptor, F_GETFL)
                guard flags >= 0, fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0,
                      fcntl(fd, F_SETNOSIGPIPE, 1) == 0 else { throw POSIXError(.EIO) }
                var offset = 0
                while offset < data.count {
                    guard !lock.withLock({ cancelled }) else { throw CancellationError() }
                    var event = pollfd(fd: fd, events: Int16(POLLOUT), revents: 0)
                    let ready = poll(&event, 1, 50)
                    if ready < 0 { if errno == EINTR { continue }; throw POSIXError(.EIO) }
                    if ready == 0 { continue }
                    let count = data.withUnsafeBytes { bytes in
                        Darwin.write(fd, bytes.baseAddress!.advanced(by: offset), min(data.count - offset, 64 * 1024))
                    }
                    if count < 0 {
                        if errno == EINTR || errno == EAGAIN { continue }
                        throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                    }
                    guard count > 0 else { throw POSIXError(.EIO) }
                    offset += count
                }
            }
            func cancel() {
                lock.withLock {
                    guard !cancelled else { return }
                    cancelled = true
                    // The writer closes its own descriptor only after its last
                    // poll/write returns; no fd-reuse race with actor cleanup.
                    queue.async { [self] in try? input.close(); finished.leave() }
                }
            }
            func join() async {
                await withCheckedContinuation { continuation in
                    finished.notify(queue: .global(qos: .utility)) { continuation.resume() }
                }
            }
        }

        nonisolated var residentMemoryBytes: UInt64? {
            var info = proc_taskinfo()
            let size = Int32(MemoryLayout<proc_taskinfo>.size)
            guard proc_pidinfo(processIdentifier, PROC_PIDTASKINFO, 0, &info, size) == size else { return nil }
            return info.pti_resident_size
        }

        func load(package: URL, allowCustomCode: Bool = false) async throws -> LoadedPackage {
            let answer = try await request(["op": "load", "path": package.path,
                                           "allow_custom_code": allowCustomCode])
            return LoadedPackage(architecture: answer.architecture ?? "", seconds: answer.seconds ?? 0,
                                 executedCustomCode: answer.customCode ?? false)
        }

        func rawTextTokenCount(_ text: String) async -> Int? {
            guard tokens == nil, generationID == nil,
                  let answer = try? await request(["op": "count_text", "text": text]),
                  let count = answer.rawTokenCount, count >= 0 else { return nil }
            return count
        }

        func count(messages: [[String: String]], template: [String: String], cacheEpoch: UInt64? = nil) async throws -> Int {
            try await countedPrompt(messages: messages, template: template, cacheEpoch: cacheEpoch).tokens
        }

        struct PromptCount: Sendable {
            let tokens: Int
        }

        func countedPrompt(messages: [[String: String]], template: [String: String], cacheEpoch: UInt64? = nil) async throws -> PromptCount {
            var body: [String: Any] = ["op": "count", "messages": messages, "template": templateValues(template)]
            if let cacheEpoch { body["cache_epoch"] = cacheEpoch }
            let answer = try await request(body)
            guard let count = answer.promptTokens, count >= 0 else {
                throw SessionError.engine(code: "invalid_token_count", detail: "")
            }
            return .init(tokens: count)
        }

        func count(prompt: ExternalAgentProtocol.Prompt, cacheEpoch: UInt64? = nil) async throws -> Int {
            try await countedPrompt(prompt: prompt, cacheEpoch: cacheEpoch).tokens
        }

        func countedPrompt(prompt: ExternalAgentProtocol.Prompt, cacheEpoch: UInt64? = nil) async throws -> PromptCount {
            var body: [String: Any] = ["op": "count", "prompt": try prompt.object()]
            if let cacheEpoch { body["cache_epoch"] = cacheEpoch }
            if runsIsolatedAgent { body["isolated_agent"] = true }
            let answer = try await request(body)
            guard let count = answer.promptTokens, count >= 0 else { throw ExternalAgentProtocol.Failure.invalidStream }
            return .init(tokens: count)
        }

        struct AgentContinuationSuspension: Sendable {
            let retained: Bool
            let promptTokens: Int
        }

        func suspendAgentContinuation(maximumBytes: Int) async -> AgentContinuationSuspension {
            runsIsolatedAgent = true
            let parentTokens = lastGenerationCost?.promptTokens ?? lastReuse?.prompt ?? 0
            guard tokens == nil, generationID == nil,
                  let answer = try? await request(["op": "suspend_agent", "maximum_bytes": maximumBytes])
            else { return .init(retained: false, promptTokens: parentTokens) }
            return .init(retained: answer.reusedTokens == 1,
                         promptTokens: parentTokens > 0 ? parentTokens : answer.promptTokens ?? 0)
        }

        func finishAgentIsolationWithoutRestoring() {
            // Epoch invalidation already fences the old worker cache. Leave
            // child request mode without a reset or stale parent restoration.
            runsIsolatedAgent = false
        }

        func resumeAgentContinuation() async -> Bool {
            defer { runsIsolatedAgent = false }
            guard tokens == nil, generationID == nil,
                  let answer = try? await request(["op": "resume_agent"])
            else { return false }
            return answer.reusedTokens == 1
        }

        private func templateValues(_ values: [String: String]) -> [String: Any] {
            values.mapValues { value -> Any in
                if value == "true" { return true }
                if value == "false" { return false }
                return value
            }
        }

        func chatStream(messages: [[String: String]], parameters: GenerateParameters,
                        template: [String: String], contextLimit: Int,
                        prompt: ExternalAgentProtocol.Prompt? = nil,
                        reasoningBudget: Int? = nil,
                        promptProgress: PromptProcessingProgress? = nil,
                        generationProgress: GenerationProgress? = nil,
                        stoppedPassCapture: AgentStoppedPassCapture? = nil,
                        inspection: ContextInspectionPass? = nil, cacheEpoch: UInt64? = nil) throws -> AsyncThrowingStream<Generation, Error> {
            guard !closed, !closing, tokens == nil, generationID == nil, process.isRunning else {
                throw SessionError.closed
            }
            clearPendingContextMeasurement()
            expectsContextMeasurement = false
            var sampling: [String: Any] = ["temperature": parameters.temperature,
                "top_p": parameters.topP, "top_k": parameters.topK, "min_p": parameters.minP,
                "repetition_context_size": parameters.repetitionContextSize,
                "presence_context_size": parameters.presenceContextSize,
                "frequency_context_size": parameters.frequencyContextSize,
                "kv_group_size": parameters.kvGroupSize, "quantized_kv_start": parameters.quantizedKVStart]
            sampling["seed"] = parameters.seed
            sampling["repetition_penalty"] = parameters.repetitionPenalty
            sampling["presence_penalty"] = parameters.presencePenalty
            sampling["frequency_penalty"] = parameters.frequencyPenalty
            sampling["max_kv_size"] = parameters.maxKVSize
            sampling["kv_bits"] = parameters.kvBits
            let id = nextID; nextID += 1
            let pair = AsyncThrowingStream<Generation, Error>.makeStream()
            generationID = id
            self.promptProgress = promptProgress
            self.generationProgress = generationProgress
            self.stoppedPassCapture = stoppedPassCapture
            self.agentPassCapture = AgentPassScope.current
            generationInspection = inspection
            generationWallClock = AgentPassTimingScope.current?.clock
            promptWallSpan = generationWallClock?.begin(.contextBuild)
            measuredSegment = ReasoningSegmentTracker(renderedSuffix: "")
            progressTokenLimit = contextLimit
            agentPrompt = prompt
            agentOutput = ""; agentDisplayed = ""; agentSequence = 0; agentPreviousToken = nil
            stopWasRequested = false
            lastGenerationCost = nil
            outputNormalizer = OutputNormalizer()
            tokens = pair.continuation
            do {
                var body: [String: Any] = ["id": id, "op": "generate", "messages": messages,
                    "max_tokens": parameters.maxTokens ?? 4096, "sampling": sampling,
                    "template": templateValues(template), "context_limit": contextLimit]
                if runsIsolatedAgent { body["isolated_agent"] = true }
                if let cacheEpoch { body["cache_epoch"] = cacheEpoch }
                body["interruptible_pass"] = agentPassCapture != nil && !runsIsolatedAgent
                body["detect_repetition"] = agentPassCapture != nil
                agentPassCapture?.markProducerObservation()
                if let prompt { body["prompt"] = try prompt.object() }
                if let inspection {
                    body["generation_metrics"] = true
                    body["metrics_run_id"] = inspection.recorder.snapshot.runID.uuidString
                    body = ContextTokenWireHints.adding(to: body,
                        snippets: inspection.recorder.tokenSnippetsForWorker(inspection.id))
                }
                if let reasoningBudget, reasoningBudget > 0 { body["reasoning_budget"] = reasoningBudget }
                // Old workers ignore this opt-in; old apps never request events
                // that their terminal-message reader would mistake for Done.
                if promptProgress != nil { body["prompt_progress"] = true }
                try write(body)
            } catch {
                failTransport(error)
            }
            pair.continuation.onTermination = { [weak self] termination in
                if case .cancelled = termination { Task { await self?.stop() } }
            }
            return pair.stream
        }

        /// Retained for the diagnostic window; normal chat consumes throwing
        /// Generation events and therefore cannot turn a worker error into success.
        func generate(messages: [[String: String]], maximumTokens: Int) -> AsyncStream<Event> {
            AsyncStream { continuation in
                let task = Task {
                    do {
                        var parameters = GenerateParameters()
                        parameters.maxTokens = maximumTokens
                        for try await event in try chatStream(messages: messages, parameters: parameters,
                                                              template: [:], contextLimit: 32768) {
                            switch event {
                            case .chunk(let text): continuation.yield(.token(text))
                            case .info(let info): continuation.yield(.finished(tokens: info.generationTokenCount,
                                seconds: info.promptTime + info.generateTime, stopped: info.stopReason == .cancelled))
                            case .toolCall: break
                            }
                        }
                    } catch { }
                    continuation.finish()
                }
                continuation.onTermination = { _ in task.cancel() }
            }
        }

#if DEBUG
        private var beforeContextCancelWriteForTesting: (@Sendable () -> Void)?
        func holdContextCancelWriteForTesting(_ hold: @escaping @Sendable () -> Void) {
            beforeContextCancelWriteForTesting = hold
        }
#endif

        func cancelContextMeasurement(runID: UUID? = nil) {
            guard let pending = pendingContextMeasurement, runID == nil || pending.recorder?.runID == runID else { return }
            clearPendingContextMeasurement()
            try? write(["op": "cancel_context"], diagnostic: true)
        }

        func stop() async {
            cancelContextMeasurement()
            finishGenerationProgress()
            guard let id = generationID else {
                // cancel_context can still be queued when generation has
                // already ended. Leave its frame and the worker intact.
                if io.writer.hasPendingRequestWrites { await shutdown(reason: "Stop while writing to worker") }
                return
            }
            clearPendingContextMeasurement()
            finishPromptProgress()
            stopWasRequested = true
            try? write(["op": "stop", "preserve_checkpoint": agentPassCapture?.wasRequested == true])
            // The worker checks for Stop between 128-token prefill pieces; a
            // 2-bit 27B model reads one in about 2.5 s. Shutting down earlier
            // unloaded the model mid-task and cost a full reload;
            // Stop itself stays bounded well under six seconds.
            let deadline = ContinuousClock.now.advanced(by: .seconds(5))
            while generationID == id, process.isRunning, ContinuousClock.now < deadline {
                // Cleanup must continue even when its caller has been cancelled.
                await Task.detached { try? await Task.sleep(for: .milliseconds(20)) }.value
            }
            if generationID == id { await shutdown(reason: "Stop was not acknowledged within 5 s") }
        }

        func unload() async throws { _ = try await request(["op": "unload"]) }

        func memoryStatus() async throws -> (active: UInt64, cache: UInt64, footprint: UInt64?) {
            let result = try await request(["op": "memory_status"])
            guard let active = result.allocatorActiveBytes, let cache = result.allocatorCacheBytes else {
                throw SessionError.engine(code: "memory_measurement_unavailable", detail: "Worker allocator measurements are unavailable.")
            }
            return (active, cache, result.processPeakResidentBytes)
        }

        func recoverAttentionMemory(allowAutomatic8Bit: Bool) async throws -> String {
            let result = try await request(["op": "recover_memory", "allow_automatic_8_bit": allowAutomatic8Bit])
            return result.cacheNote ?? "cache reset; saved history will be re-prefilled"
        }

        /// A reset is acknowledged only after Python has released its cache.
        /// If the worker cannot do that, joining its exit provides the boundary.
        func resetSession() async {
            clearPendingContextMeasurement()
            finishGenerationProgress()
            finishStoppedPassCapture()
            do { _ = try await request(["op": "reset_session"]) }
            catch { await shutdown(reason: "session reset failed") }
            agentPrompt = nil
            agentOutput = ""; agentDisplayed = ""; agentPreviousToken = nil
            outputNormalizer = OutputNormalizer()
            lastReuse = nil
            lastGenerationCost = nil
        }

        /// Why the worker stopped, recorded once; an Agent run that has to
        /// restore its model names it in its trace.
        private(set) var shutdownReason: String?

        func shutdown(gracePeriod: TimeInterval = 2, reason: String = "shut down by the app") async {
            clearPendingContextMeasurement()
            finishPromptProgress()
            finishGenerationProgress()
            if shutdownReason == nil { shutdownReason = reason }
            if let shutdownTask { await shutdownTask.value; return }
            if closed { return }
            closing = true
            TerminalBackgroundProcesses.shared.observeLaunchRoot(launch, pid: processIdentifier)
            let io = io, launch = launch, exit = exit
            let identity = launchIdentity, leadsGroup = launchLeadsGroup
            io.cancel()
            let task = Task.detached(priority: .utility) {
                let registry = TerminalBackgroundProcesses.shared
                _ = await registry.terminateLaunchAndWait(launch)
                if let identity {
                    _ = await MCPProcessTree.terminate(identity, leadsGroup: leadsGroup,
                        grace: .seconds(max(0, min(gracePeriod, 1)))).value
                }
                await io.join()
                // Foundation, not the shared registry, reaps its direct child.
                await exit.wait()
                registry.finishLaunch(launch)
            }
            shutdownTask = task
            await task.value
            closed = true
            finishAllPending(detail: transportDiagnostic)
        }

        var isRunning: Bool { !closed && !closing && process.isRunning }

        private func request(_ body: [String: Any]) async throws -> WorkerMessage {
            try Task.checkCancellation()
            guard !closed, !closing, process.isRunning else { throw SessionError.closed }
            let id = nextID; nextID += 1
            var payload = body; payload["id"] = id
            let op = body["op"] as? String
            // A count waits behind a running generation (a 2-bit 27B step read
            // for up to 195 s). Timing it out or cancelling it would shut the
            // worker down with the model in it (Bonsai's mid-run unload).
            // Only the answer is abandoned; a late one is ignored.
            let abandons = op == "count_text" || op == "memory_status" || op == "count" || op == "suspend_agent" || op == "resume_agent"
            let timeoutSeconds = op == "count_text" ? 2 : op == "load" ? 600 : (op == "count" ? 300 : (op == "reset_session" ? 5 : 30))
            let deadline = Task { [weak self] in
                do { try await Task.sleep(for: .seconds(timeoutSeconds)) }
                catch { return }
                if abandons { await self?.abandon(id, SessionError.engine(code: "timeout", detail: op ?? "")) }
                else { await self?.shutdown(reason: "\(op ?? "request") timed out after \(timeoutSeconds) s") }
            }
            defer { deadline.cancel() }
            let answer = try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { continuation in
                    pending[id] = continuation
                    do { try write(payload) }
                    catch {
                        pending[id] = nil
                        Task {
                            await shutdown(reason: "worker request could not be written")
                            continuation.resume(throwing: error)
                        }
                    }
                }
            } onCancel: {
                Task {
                    if abandons { await self.abandon(id, CancellationError()) }
                    else { await self.shutdown(reason: "\(op ?? "request") was cancelled") }
                }
            }
            try Task.checkCancellation()
            try Self.check(answer)
            return answer
        }

        private func abandon(_ id: Int, _ error: Error) async {
            // A complete sent count may be abandoned while a healthy worker
            // finishes. A partial JSONL frame must be cancelled and joined.
            if io.writer.hasPendingWrites { await shutdown(reason: "cancelled or expired request while writing") }
            pending.removeValue(forKey: id)?.resume(throwing: error)
        }

        private func write(_ body: [String: Any], diagnostic: Bool = false) throws {
            // Sorted keys: the tool schemas reach the template in the same order
            // on every step, so the worker's cached prefix still matches. Random
            // dictionary order broke it at token ~1,500.
            let data = try JSONSerialization.data(withJSONObject: body, options: [.sortedKeys])
            guard data.count <= 8 * 1024 * 1024 else { throw SessionError.engine(code: "request_too_large", detail: "") }
            let beforeWrite: (@Sendable () -> Void)?
#if DEBUG
            beforeWrite = diagnostic ? beforeContextCancelWriteForTesting : nil
            if diagnostic { beforeContextCancelWriteForTesting = nil }
#else
            beforeWrite = nil
#endif
            try io.writer.enqueue(data + Data("\n".utf8), diagnostic: diagnostic, beforeWrite: beforeWrite) { [weak self] error in
                Task { await self?.failTransport(error) }
            }
        }

        private static func check(_ message: WorkerMessage) throws {
            guard message.ok == true else {
                if message.error == "custom_code_not_confirmed" {
                    throw SessionError.customCodeNotConfirmed(message.detail ?? "")
                }
                throw SessionError.engine(code: message.error ?? "invalid_reply", detail: message.detail ?? "")
            }
        }

        private func clearPendingContextMeasurement() {
            if let pending = pendingContextMeasurement { pending.recorder?.workerMeasurement(pending.passID, pending: false) }
            pendingContextMeasurement = nil
        }

        private func receive(_ message: WorkerMessage) {
            // A late optional receipt can never become a token, terminal reply,
            // error or a measurement of the next generation.
            if message.event == "context_measurement" {
                guard let pending = pendingContextMeasurement, message.id == pending.requestID else { return }
                defer { clearPendingContextMeasurement() }
                if let measured = message.contextMeasurement, measured.valid,
                   measured.counts.values.allSatisfy({ $0 >= 0 && $0 <= pending.tokens }),
                   measured.counts.values.reduce(0, +) == pending.tokens,
                   measured.counts.keys.allSatisfy({ ContextTokenCategory(rawValue: $0) != nil && $0 != "free" && $0 != "cached" }) {
                    pending.recorder?.update(pending.passID) {
                        $0.tokenBreakdown = .init(counts: Dictionary(uniqueKeysWithValues: measured.counts.map {
                            (ContextTokenCategory(rawValue: $0.key)!, $0.value) }), renderedTokens: pending.tokens,
                            approximate: measured.approximate, boundaryAdjustment: measured.adjustment,
                            usesEngineScaledCount: measured.scaled ?? false)
                    }
                }
                return
            }
            if message.event == "protocol_error" {
                failTransport(ExternalAgentProtocol.Failure.invalidStream)
                return
            }
            if let id = message.id, id == generationID {
                if message.event == "prepared_metrics" {
                    expectsContextMeasurement = message.contextMeasurement?.pending == true
                    promptWallSpan?.end()
                    promptWallSpan = generationWallClock?.begin(.prefill)
                    if let inspection = generationInspection,
                       let total = message.promptTokens, let reused = message.reusedTokens,
                       total >= 0, total <= progressTokenLimit, reused >= 0, reused <= total {
                        inspection.recorder.update(inspection.id) {
                            $0.promptTokens = total; $0.reusedTokens = reused
                            $0.evaluatedTokens = total - reused
                            $0.cache = reused > 0 ? .reused : .fresh
                            if reused == 0 {
                                $0.cacheInvalidationSegment = message.cacheBreakAtToken == nil
                                    ? "cache/unavailable-or-unsupported" : "template/rendered-history"
                            }
                            $0.prepared = true
                            if let measurement = message.contextMeasurement, measurement.valid,
                               measurement.counts.values.allSatisfy({ $0 >= 0 && $0 <= total }),
                               measurement.counts.values.reduce(0, +) == total,
                               measurement.counts.keys.allSatisfy({ ContextTokenCategory(rawValue: $0) != nil && $0 != "free" && $0 != "cached" }) {
                                $0.tokenBreakdown = .init(counts: Dictionary(uniqueKeysWithValues:
                                    measurement.counts.map { (ContextTokenCategory(rawValue: $0.key)!, $0.value) }),
                                    renderedTokens: total, approximate: measurement.approximate,
                                    boundaryAdjustment: measurement.adjustment, usesEngineScaledCount: measurement.scaled ?? false)
                            }
                            if let position = message.cacheBreakAtToken, position >= 0, position <= total {
                                $0.cacheBreakAtToken = position
                            }
                        }
                        if let position = message.cacheBreakAtToken, position >= 0, position <= total {
                            Logger(subsystem: "io.github.abgitdev.llmmini", category: "PromptCheckpoint").info(
                                "External MLX cache break at \(position) tokens")
                        }
                    }
                    return
                }
                if message.event == "prompt_progress" {
                    if let update = message.promptProgress(within: progressTokenLimit) {
                        promptProgress?.record(processedTokens: update.processed, totalTokens: update.total)
                    }
                    return
                }
                finishPromptProgress()
                if message.event == "token", decodeWallSpan == nil {
                    promptWallSpan?.end(); promptWallSpan = nil
                    decodeWallSpan = generationWallClock?.begin(.decode)
                }
                if let prompt = agentPrompt {
                    receiveAgent(message, id: id, prompt: prompt)
                    return
                }
                if message.event == "token" {
                    if message.text?.isEmpty == false { agentPassCapture?.recordGeneratedUnit() }
                    recordMeasuredToken(message)
                    // Keep measurements of bytes already produced, but a local
                    // Stop fences presentation until the worker's joined Done.
                    guard !stopWasRequested else { return }
                    outputNormalizer.prepare(protocol: message.outputProtocol, renderedSuffix: message.reasoningPrefix)
                    let text = outputNormalizer.consume(message.text ?? "")
                    if !text.isEmpty { tokens?.yield(.chunk(text)) }
                    return
                }
                recordMeasuredCompletion(message)
                let continuation = tokens
                finishGenerationProgress()
                tokens = nil; generationID = nil
                do {
                    try Self.check(message)
                    let stopped = stopWasRequested || message.stopped == true
                    let tail = outputNormalizer.finish()
                    if !stopWasRequested, !tail.isEmpty { continuation?.yield(.chunk(tail)) }
                    lastReuse = (message.promptTokens ?? 0, message.reusedTokens ?? 0, message.cacheNote)
                    if !stopped {
                        lastGenerationCost = (message.promptTokens, message.reusedTokens, message.promptSeconds)
                    }
                    continuation?.yield(.info(GenerateCompletionInfo(promptTokenCount: message.promptTokens ?? 0,
                        generationTokenCount: message.tokens ?? 0, promptTime: message.promptSeconds ?? 0,
                        generationTime: max(0.000001, message.generateSeconds ?? message.seconds ?? 0),
                        stopReason: stopped ? .cancelled : (message.finishReason == "length" ? .length : .stop))))
                    continuation?.finish()
                } catch { continuation?.finish(throwing: error) }
                return
            }
            guard let id = message.id, let continuation = pending.removeValue(forKey: id) else { return }
            continuation.resume(returning: message)
        }

        private func recordMeasuredToken(_ message: WorkerMessage) {
            guard let inspection = generationInspection, message.countsAsToken == true,
                  let decodedToken = message.decodedToken, let seconds = message.tokenSeconds,
                  seconds.isFinite, seconds >= 0 else { return }
            if let prefix = message.reasoningPrefix {
                measuredSegment = ReasoningSegmentTracker(renderedSuffix: prefix)
            }
            let wasReasoning = measuredSegment.isReasoning
            measuredSegment.consume(decodedToken)
            inspection.recorder.firstOutput(inspection.id)
            inspection.recorder.recordToken(inspection.id,
                reasoning: wasReasoning || measuredSegment.isReasoning, seconds: seconds)
        }

        private func recordMeasuredCompletion(_ message: WorkerMessage) {
            guard let inspection = generationInspection else { return }
            inspection.recorder.update(inspection.id) {
                if let total = message.promptTokens { $0.promptTokens = total }
                if let reused = message.reusedTokens { $0.reusedTokens = reused }
                if let total = message.promptTokens, let reused = message.reusedTokens {
                    $0.evaluatedTokens = max(0, total - reused)
                    $0.cache = reused > 0 ? .reused : .fresh
                }
                if let seconds = message.promptSeconds { $0.prefillSeconds = seconds }
                if let seconds = message.generateSeconds { $0.decodeSeconds = seconds }
                if let tokens = message.tokens { $0.generationTokens = tokens }
                if message.tokens == 0 {
                    $0.reasoningTokens = 0; $0.answerTokens = 0
                    $0.reasoningSeconds = 0; $0.answerSeconds = 0
                }
                $0.draftedTokens = 0; $0.acceptedTokens = 0
                $0.prepared = $0.prepared || message.promptTokens != nil
                $0.completed = message.event == "done" && message.stopped != true
            }
            if expectsContextMeasurement, message.event == "done", message.stopped != true, let id = message.id,
               let total = message.promptTokens, total >= 0 {
                clearPendingContextMeasurement()
                pendingContextMeasurement = PendingContextMeasurement(requestID: id, pass: inspection, tokens: total)
                inspection.recorder.workerMeasurement(inspection.id, pending: true)
            }
            generationInspection = nil
            measuredSegment = ReasoningSegmentTracker(renderedSuffix: "")
        }

        private func receiveAgent(_ message: WorkerMessage, id: Int, prompt: ExternalAgentProtocol.Prompt) {
            // Preserve only a verified internal checkpoint interruption. Other
            // failed terminals must join the worker before reporting failure.
            var checkpointInterrupted = false
            let terminal = message.event != "token"
            if terminal {
                finishGenerationProgress(); recordMeasuredCompletion(message)
                finishStoppedPassCapture()
            }
            do {
                if message.event == "token" {
                    guard let sequence = message.sequence, let text = message.text else {
                        throw ExternalAgentProtocol.Failure.invalidStream
                    }
                    // A duplicated transport event never creates duplicated
                    // model bytes or an extra mutation. Gaps/conflicts fail.
                    if sequence == agentSequence - 1, text == agentPreviousToken { return }
                    guard sequence == agentSequence else {
                        throw ExternalAgentProtocol.Failure.invalidStream
                    }
                    if message.text?.isEmpty == false { agentPassCapture?.recordGeneratedUnit() }
                    recordMeasuredToken(message)
                    agentSequence += 1; agentPreviousToken = text
                    stoppedPassCapture?.append(text)
                    agentOutput += text
                    // Stop suppresses presentation, while the joined worker's
                    // already-produced tokens still belong to its measurements.
                    guard !stopWasRequested else { return }
                    generationProgress?.recordValidatedToken(decoded: message.decodedToken ?? text,
                        countsAsToken: message.countsAsToken ?? true, reasoningPrefix: message.reasoningPrefix)
                    let visible = prompt.version == 3 ? "" : ExternalAgentProtocol.visiblePrefix(agentOutput)
                    if visible.hasPrefix(agentDisplayed) {
                        let delta = String(visible.dropFirst(agentDisplayed.count))
                        if !delta.isEmpty { tokens?.yield(.chunk(delta)) }
                        agentDisplayed = visible
                    }
                    return
                }
                try Self.check(message)
                if let repeated = message.repetition {
                    guard message.event == "done", message.stopped == true, message.sequence == agentSequence,
                          let capture = agentPassCapture,
                          ["exact", "prose"].contains(repeated.detector),
                          repeated.unitsCut >= 0, repeated.period > 0, repeated.unitsCut <= Int.max - repeated.period,
                          (repeated.detector == "exact" && repeated.unit == "tokens"
                            && (1...512).contains(repeated.period) && repeated.cycles >= 16
                            && (repeated.unitsCut + repeated.period >= 3072
                                || repeated.period <= 8 && repeated.unitsCut + repeated.period >= 256)
                           || repeated.detector == "prose" && repeated.unit == "characters"
                            && (512...1024).contains(repeated.period) && repeated.cycles >= 8
                            && repeated.unitsCut + repeated.period >= 4096),
                          ["tokens", "characters"].contains(repeated.unit),
                          ["answer", "reasoning", "tool_arguments"].contains(repeated.zone),
                          repeated.cutByte >= 0, repeated.cutByte <= agentOutput.utf8.count,
                          let prefix = String(data: Data(agentOutput.utf8).prefix(repeated.cutByte), encoding: .utf8)
                    else { throw ExternalAgentProtocol.Failure.invalidStream }
                    agentOutput = prefix
                    let receipt = AgentRepetitionReceipt(detector: repeated.detector, period: repeated.period,
                        cycles: repeated.cycles, unitsCut: repeated.unitsCut, unit: repeated.unit,
                        zone: repeated.zone, cutByte: repeated.cutByte)
                    capture.recordRepetition(receipt, retained: AgentStoppedPassCapture.suffix(prefix),
                        parsePrefix: ChatContentPolicy.boundedFragment(prefix, maximumBytes: ChatContentPolicy.maxAssistantOutputBytes, marker: "").value,
                        completePrefix: prefix.utf8.count <= ChatContentPolicy.maxAssistantOutputBytes)
                }
                if stopWasRequested || message.stopped == true {
                    if let capture = agentPassCapture, capture.wasRequested {
                        guard message.event == "done", message.sequence == agentSequence else { throw ExternalAgentProtocol.Failure.invalidStream }
                        capture.recordCacheRetention(message.cacheRetention ?? "unmeasured",
                            tokens: message.retainedPrefixTokens.flatMap { $0 >= 0 ? $0 : nil })
                        if message.stopped != true {
                            // Done can already be in the pipe when the click
                            // wins the actor race. Keep its normally validated
                            // complete calls, then deliver at the boundary.
                            let specs: [ToolSpec] = prompt.tools.map { $0.mapValues(ExternalAgentProtocol.sendable) }
                            let parsed: ExternalAgentProtocol.Parsed
                            if prompt.version == 3, let response = message.codecResponse {
                                parsed = try ExternalAgentProtocol.validate(response, raw: agentOutput, tools: specs,
                                    generationID: sessionIdentity + "_\(id)", stopped: false, finishReason: message.finishReason)
                            } else if prompt.version == 2, let dialect = prompt.dialect {
                                parsed = try ExternalAgentProtocol.parse(agentOutput, dialect: dialect, tools: specs,
                                    generationID: sessionIdentity + "_\(id)", stopped: false, finishReason: message.finishReason)
                            } else { throw ExternalAgentProtocol.Failure.invalidStream }
                            capture.record(parsed.calls)
                        } else if let response = message.codecPrefixResponse {
                            capture.record(try ExternalAgentProtocol.validateInterruptedPrefix(response, raw: agentOutput,
                                generationID: sessionIdentity + "_\(id)"))
                        }
                        checkpointInterrupted = true
                    }
                    throw CancellationError()
                }
                guard message.event == "done", let dialect = prompt.dialect,
                      message.finishReason == "stop" || message.finishReason == "length" else {
                    throw ExternalAgentProtocol.Failure.invalidStream
                }
                guard message.sequence == agentSequence else { throw ExternalAgentProtocol.Failure.invalidStream }
                let specs: [ToolSpec] = prompt.tools.map { $0.mapValues(ExternalAgentProtocol.sendable) }
                let parsed: ExternalAgentProtocol.Parsed
                if prompt.version == 3 {
                    guard let response = message.codecResponse else { throw ExternalAgentProtocol.Failure.invalidStream }
                    parsed = try ExternalAgentProtocol.validate(response, raw: agentOutput, tools: specs,
                        generationID: sessionIdentity + "_\(id)", stopped: false, finishReason: message.finishReason)
                } else {
                    parsed = try ExternalAgentProtocol.parse(agentOutput, dialect: dialect, tools: specs,
                        generationID: sessionIdentity + "_\(id)", stopped: false, finishReason: message.finishReason)
                }
                let visible = parsed.visible
                if visible.hasPrefix(agentDisplayed) {
                    let delta = String(visible.dropFirst(agentDisplayed.count))
                    if !delta.isEmpty { tokens?.yield(.chunk(delta)) }
                }
                // All calls become visible to the existing driver together,
                // after the entire response and transport terminal are valid.
                protocolTrace.record(agentOutput, backend: "external-\(prompt.dialect?.rawValue ?? "unknown")", finishReason: message.finishReason)
                for call in parsed.calls { tokens?.yield(.toolCall(call)) }
                lastReuse = (message.promptTokens ?? 0, message.reusedTokens ?? 0, message.cacheNote)
                lastGenerationCost = (message.promptTokens, message.reusedTokens, message.promptSeconds)
                tokens?.yield(.info(GenerateCompletionInfo(promptTokenCount: message.promptTokens ?? 0,
                    generationTokenCount: message.tokens ?? 0, promptTime: message.promptSeconds ?? 0,
                    generationTime: max(0.000001, message.generateSeconds ?? message.seconds ?? 0),
                    stopReason: message.finishReason == "length" ? .length : .stop)))
                tokens?.finish()
            } catch {
                if checkpointInterrupted, error is CancellationError {
                    let continuation = tokens
                    tokens = nil
                    continuation?.finish(throwing: error)
                } else { failTransport(error) }
            }
            tokens = nil; generationID = nil; agentPrompt = nil
            agentOutput = ""; agentDisplayed = ""
        }

        private func failTransport(_ error: Error) {
            finishPromptProgress()
            finishGenerationProgress()
            finishStoppedPassCapture()
            if agentPrompt != nil {
                protocolTrace.record(agentOutput, backend: "external-\(agentPrompt?.dialect?.rawValue ?? "unknown")",
                    finishReason: nil, failure: String(describing: error))
            }
            let continuation = tokens
            tokens = nil
            // Join this owned worker before publishing the failure. A broken
            // stream must not leave Python generating after the task ends.
            Task {
                await shutdown(reason: "invalid stream: \(error)")
                continuation?.finish(throwing: error)
            }
        }

        private func finishAllPending(detail: String = "") {
            clearPendingContextMeasurement()
            finishPromptProgress()
            finishGenerationProgress()
            finishStoppedPassCapture()
            if shutdownReason == nil {
                shutdownReason = detail.isEmpty ? "the worker closed" : "the worker exited: " + String(detail.suffix(300))
            }
            let error = detail.isEmpty ? SessionError.closed : SessionError.engine(code: "process_exited", detail: detail)
            if agentPrompt != nil {
                protocolTrace.record(agentOutput, backend: "external-\(agentPrompt?.dialect?.rawValue ?? "unknown")",
                    finishReason: nil, failure: String(describing: error))
            }
            for continuation in pending.values { continuation.resume(throwing: error) }
            pending.removeAll()
            tokens?.finish(throwing: error)
            tokens = nil; generationID = nil
        }

        private func finishStoppedPassCapture() {
            guard let capture = stoppedPassCapture else { return }
            let names = Set((agentPrompt?.tools ?? []).compactMap { tool -> String? in
                guard case .object(let function)? = tool["function"],
                      case .string(let name)? = function["name"] else { return nil }
                return name
            })
            capture.setDisplayText(ToolCallMarkupPresentationPolicy.visibleText(
                MLXOutputNormalizer.sanitizedText(agentOutput), toolNames: names))
            stoppedPassCapture = nil
        }

        private func finishPromptProgress() {
            promptProgress?.finish()
            promptProgress = nil
        }

        private func finishGenerationProgress() {
            promptWallSpan?.end(); promptWallSpan = nil
            decodeWallSpan?.end(); decodeWallSpan = nil
            generationWallClock = nil
            generationProgress?.finish()
            generationProgress = nil
        }
    }

    struct WorkerMessage: Decodable, Sendable {
        let id: Int?
        let event: String?
        let ok: Bool?
        let text: String?
        let sequence: Int?
        let tokens: Int?
        let seconds: Double?
        let stopped: Bool?
        struct ContextMeasurement: Decodable, Sendable {
            let counts: [String: Int]
            let adjustment: Int
            let approximate: Bool
            let scaled: Bool?
            let valid: Bool
            let pending: Bool?
            private enum CodingKeys: String, CodingKey { case counts, adjustment, approximate, scaled, pending }
            init(from decoder: Decoder) {
                let fields = try? decoder.container(keyedBy: CodingKeys.self)
                let counts = try? fields?.decode([String: Int].self, forKey: .counts)
                let adjustment = try? fields?.decode(Int.self, forKey: .adjustment)
                let approximate = try? fields?.decode(Bool.self, forKey: .approximate)
                self.counts = counts ?? [:]; self.adjustment = adjustment ?? 0
                self.approximate = approximate ?? true
                self.scaled = try? fields?.decodeIfPresent(Bool.self, forKey: .scaled)
                self.pending = try? fields?.decodeIfPresent(Bool.self, forKey: .pending)
                valid = counts != nil && adjustment != nil && approximate != nil
            }
        }
        let contextMeasurement: ContextMeasurement?
        let promptTokens: Int?
        let rawTokenCount: Int?
        let cacheRetention: String?
        let retainedPrefixTokens: Int?
        let processedTokens: Int?
        let reusedTokens: Int?
        let cacheBreakAtToken: Int?
        let cacheNote: String?
        let promptSeconds: Double?
        let generateSeconds: Double?
        let tokenSeconds: Double?
        let decodedToken: String?
        let countsAsToken: Bool?
        let reasoningPrefix: String?
        let outputProtocol: String?
        let finishReason: String?
        let codecResponse: ExternalAgentProtocol.CodecResponse?
        let codecPrefixResponse: ExternalAgentProtocol.CodecResponse?
        let repetition: RepetitionMessage?
        let architecture: String?
        let customCode: Bool?
        let error: String?
        let detail: String?
        let allocatorActiveBytes: UInt64?
        let allocatorCacheBytes: UInt64?
        let processPeakResidentBytes: UInt64?

        private enum CodingKeys: String, CodingKey {
            case id, event, ok, text, sequence, tokens, seconds, stopped, architecture, error, detail
            case allocatorActiveBytes = "allocator_active_bytes"
            case allocatorCacheBytes = "allocator_cache_bytes"
            case processPeakResidentBytes = "process_peak_resident_bytes"
            case codecResponse = "codec_response"
            case codecPrefixResponse = "codec_prefix_response"
            case repetition
            case customCode = "custom_code"
            case rawTokenCount = "raw_token_count"
            case cacheRetention = "cache_retention"
            case retainedPrefixTokens = "retained_prefix_tokens"
            case promptTokens = "prompt_tokens"
            case contextMeasurement = "context_measurement"
            case processedTokens = "processed_tokens"
            case reusedTokens = "reused_tokens"
            case cacheBreakAtToken = "cache_break_at_token"
            case cacheNote = "cache_note"
            case promptSeconds = "prompt_seconds"
            case generateSeconds = "generate_seconds"
            case tokenSeconds = "token_seconds"
            case decodedToken = "decoded_token"
            case countsAsToken = "counts_as_token"
            case reasoningPrefix = "reasoning_prefix"
            case outputProtocol = "output_protocol"
            case finishReason = "finish_reason"
        }

        struct RepetitionMessage: Decodable, Sendable {
            let detector: String
            let period: Int
            let cycles: Int
            let unitsCut: Int
            let unit: String
            let zone: String
            let cutByte: Int
            enum CodingKeys: String, CodingKey {
                case detector, period, cycles, unit, zone
                case unitsCut = "units_cut", cutByte = "cut_byte"
            }
        }

        func promptProgress(within contextLimit: Int) -> (processed: Int, total: Int)? {
            guard event == "prompt_progress", let processed = processedTokens, let total = promptTokens,
                  total > 0, total <= contextLimit, processed >= 0, processed <= total else { return nil }
            return (processed, total)
        }

        /// One bounded JSON object per line. Malformed transport closes the
        /// owned session instead of dropping bytes or waiting for a later reply.
        final class LineReader: @unchecked Sendable {
            let stream: AsyncStream<WorkerMessage>
            private let task: Task<Void, Never>
            init(_ handle: FileHandle) {
                let pair = AsyncStream<WorkerMessage>.makeStream()
                stream = pair.stream
                let continuation = pair.continuation
                let task = Task.detached(priority: .utility) {
                    defer { try? handle.close(); continuation.finish() }
                    let fd = handle.fileDescriptor, flags = fcntl(handle.fileDescriptor, F_GETFL)
                    guard flags >= 0, fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0 else { return }
                    var buffer = Data(), bytes = [UInt8](repeating: 0, count: 8192)
                    while !Task.isCancelled {
                        var event = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
                        let ready = Darwin.poll(&event, 1, 50)
                        if ready < 0 { if errno == EINTR { continue }; break }
                        if ready == 0 { continue }
                        let count = Darwin.read(fd, &bytes, bytes.count)
                        if count < 0 { if errno == EINTR || errno == EAGAIN { continue }; break }
                        if count == 0 { break }
                        buffer.append(contentsOf: bytes.prefix(count))
                        while let index = buffer.firstIndex(of: 0x0A) {
                            let line = buffer[buffer.startIndex..<index]
                            buffer = buffer[buffer.index(after: index)...]
                            guard line.count <= 4 * 1024 * 1024,
                                  let message = try? JSONDecoder().decode(WorkerMessage.self, from: Data(line)) else {
                                continuation.yield(WorkerMessage.invalidTransport); return
                            }
                            continuation.yield(message)
                        }
                        if buffer.count > 4 * 1024 * 1024 { continuation.yield(WorkerMessage.invalidTransport); return }
                    }
                }
                self.task = task
                continuation.onTermination = { _ in task.cancel() }
            }
            func cancel() { task.cancel() }
            func join() async { await task.value }
        }

        private static var invalidTransport: WorkerMessage {
            try! JSONDecoder().decode(WorkerMessage.self, from: Data(#"{"event":"protocol_error"}"#.utf8))
        }
    }
}


extension ExternalMLXEngine {
    /// Map the external template's reasoning delimiters to the chat's existing
    /// parser, retaining split delimiters until their final character arrives.
    struct OutputNormalizer {
        private var harmony: HarmonyToolProtocol.Stream?

        mutating func prepare(protocol name: String?, renderedSuffix: String?) {
            guard name == "harmony-v1", harmony == nil else { return }
            harmony = HarmonyToolProtocol.Stream(renderedSuffix: renderedSuffix ?? "")
        }

        private static let markers: [(String, String)] = ["think", "think_fast", "think_faster"].flatMap {
            [("<ifm|\($0)>", "<think>"), ("</ifm|\($0)>", "</think>")]
        }
        private var pending = ""

        mutating func consume(_ chunk: String) -> String {
            if harmony != nil { return Self.text(harmony!.consume(chunk)) }
            pending += chunk
            for (marker, replacement) in Self.markers {
                pending = pending.replacingOccurrences(of: marker, with: replacement)
            }
            let maximum = min(pending.count, Self.markers.map { $0.0.count }.max() ?? 0)
            if maximum > 0 {
                for count in stride(from: maximum, through: 1, by: -1) {
                    let suffix = String(pending.suffix(count))
                    if Self.markers.contains(where: { $0.0.hasPrefix(suffix) }) {
                        let end = pending.index(pending.endIndex, offsetBy: -count)
                        let result = String(pending[..<end])
                        pending = suffix
                        return result
                    }
                }
            }
            defer { pending = "" }
            return pending
        }

        mutating func finish() -> String {
            if harmony != nil { return Self.text(harmony!.finish()) }
            defer { pending = "" }
            return Self.markers.contains(where: { $0.0.hasPrefix(pending) }) ? "" : pending
        }

        private static func text(_ events: [Generation]) -> String {
            events.compactMap { if case .chunk(let text) = $0 { text } else { nil } }.joined()
        }
    }

    /// A process-local admission, never restored as permission from a saved chat.
    struct ChatBinding: Hashable, Sendable {
        let layout: Layout
        let description: Description
        let packageFingerprint: String
        let customCodeFile: String?
        var confirmed = false
        var agent: ExternalAgentProtocol.Capability? = nil
        var agentBindingDigest: String? {
            guard let agent else { return nil }
            let value = "external-agent-" + ((agent.dialect == .tokenizer || agent.dialect == .defaultJSON) ? "3:" : "2:") + consentKey + ":" + agent.dialect.rawValue + ":" + agent.templateSHA256
            return SHA256.hash(data: Data(value.utf8)).map { String(format: "%02x", $0) }.joined()
        }
        var isAuthorized: Bool { customCodeFile == nil || confirmed }
        var consentKey: String { packageFingerprint + ":" + (layout.adapter?.digest ?? "")
            + ":" + layout.root.path + ":" + description.executable + ":" + description.python + ":" + description.mlx + ":" + description.mlxLM
            + ":" + (description.environmentFingerprint ?? "")
            + ":" + (description.adapterVersions ?? [:]).sorted { $0.key < $1.key }.map { $0.key + "=" + $0.value }.joined(separator: ";") }

        func validateSelection() throws {
            if let base = layout.selectionBase {
                guard try ExternalEngineVersions.selected(beside: .init(root: base)).root == layout.root else {
                    throw ExternalModelAdapters.Failure.changed
                }
            }
            guard let adapter = layout.adapter else { return }
            try adapter.revalidate()
            if adapter.directory.deletingLastPathComponent().lastPathComponent == "versions" {
                let root = adapter.directory.deletingLastPathComponent().deletingLastPathComponent()
                guard try ExternalModelAdapters.selection(in: root).current == adapter.directory.lastPathComponent else {
                    throw ExternalModelAdapters.Failure.changed
                }
            }
        }
    }

    static var textChatOnly: String {
        String(localized: "The external MLX engine currently supports text chat. Turn off Agent, Computer and Council, and remove image or video attachments.")
    }

    static func chatBinding(for model: DiscoveredModel, layout: Layout,
                            description: Description) -> ChatBinding? {
        let nativeFallback = model.isLoadable && model.architecture == BonsaiNativeLoader.modelType
            && layout.adapter != nil
        guard model.packageFormat == .mlxSafetensors,
              nativeFallback || (!model.isLoadable && !model.incompatibilities.isEmpty),
              model.incompatibilities.allSatisfy({ reason in
                  switch reason {
                  case .unsupportedArchitecture, .requiresCustomModelCode: true
                  case .requiresDedicatedRuntime: layout.adapter != nil
                  default: false
                  }
              }),
              let data = try? BoundedFileReader.completeData(
                  at: model.sourceURL.appendingPathComponent("config.json"), maximumBytes: 4 * 1024 * 1024),
              let config = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }
        if let adapter = layout.adapter {
            guard (try? adapter.revalidate()) != nil, adapter.manifest.accepts(config),
                  description.adapterDigest == adapter.digest,
                  let fingerprint = LLMEngine.modelContinuityFingerprint(for: LLMEngine.continuityInspection(for: model))
            else { return nil }
            return ChatBinding(layout: layout, description: description, packageFingerprint: fingerprint,
                               customCodeFile: adapter.manifest.name + " " + adapter.manifest.version + " · adapter.py + runtime/",
                               agent: ExternalAgentProtocol.capability(config: config, directory: model.sourceURL, layout: layout, description: description))
        }
        let custom = config["model_file"] as? String
        // These loaders describe other weight formats; mlx-lm cannot execute them.
        guard !["requires_runtime", "runtime", "loader"].contains(where: { config[$0] != nil }),
              custom?.isEmpty == false || model.architecture.map(description.builds) == true,
              let fingerprint = LLMEngine.modelContinuityFingerprint(for: LLMEngine.continuityInspection(for: model))
        else { return nil }
        return ChatBinding(layout: layout, description: description,
                           packageFingerprint: fingerprint, customCodeFile: custom,
                           agent: ExternalAgentProtocol.capability(config: config, directory: model.sourceURL, layout: layout, description: description))
    }
}


extension ExternalMLXEngine {
    struct MemoryAdmission: Equatable, Sendable {
        let weightBytes: UInt64
        let availableBytes: UInt64
        let reserveBytes: UInt64

        var missingBytes: UInt64 {
            let required = weightBytes + reserveBytes
            return required > availableBytes ? required - availableBytes : 0
        }

        var refusalDescription: String {
            func size(_ bytes: UInt64) -> String {
                ModelLoadMemory.size(bytes)
            }
            return String(localized: "Loading needs \(size(weightBytes)) for model weights and \(size(reserveBytes)) of reserve; \(size(availableBytes)) is currently available. Free \(size(missingBytes)) and try again.")
        }
    }

    static func memoryAdmission(weightBytes: Int64, physicalBytes: UInt64,
                                usedBytes: UInt64?) throws -> MemoryAdmission {
        guard weightBytes > 0, let usedBytes, usedBytes < physicalBytes else {
            throw SessionError.engine(code: "memory_unavailable", detail: String(localized: "Low memory. An unused model can be unloaded."))
        }
        // Keep the established reserve. This snapshot explains admission; it
        // neither grants allocation credit for another process nor uses swap.
        return MemoryAdmission(weightBytes: UInt64(weightBytes),
            availableBytes: physicalBytes - usedBytes,
            reserveBytes: max(UInt64(2 * 1024 * 1024 * 1024), physicalBytes / 10))
    }

    static func validateMemoryAdmission(weightBytes: Int64,
        physicalBytes: UInt64 = ProcessInfo.processInfo.physicalMemory,
        usedBytes: UInt64? = SystemMemoryMetrics.usedPhysicalBytes()) throws {
        let admission = try memoryAdmission(weightBytes: weightBytes, physicalBytes: physicalBytes, usedBytes: usedBytes)
        guard admission.missingBytes == 0 else {
            throw SessionError.engine(code: "memory_budget", detail: admission.refusalDescription)
        }
    }
}

/// Versioned environments keep the old interpreter and packages intact. An
/// explicit installation selects a new permanent path only after verification.
enum ExternalEngineVersions {
    struct Selection: Codable, Equatable {
        let current: String?
        let previous: String?
        let canRollback: Bool
    }
    static func catalog(for base: ExternalMLXEngine.Layout) -> URL {
        base.root.deletingLastPathComponent().appendingPathComponent(base.root.lastPathComponent + "-versions")
    }
    static func selectionURL(for base: ExternalMLXEngine.Layout) -> URL {
        base.root.deletingLastPathComponent().appendingPathComponent(base.root.lastPathComponent + "-selection.json")
    }
    static func selection(for base: ExternalMLXEngine.Layout) throws -> Selection {
        let url = selectionURL(for: base)
        guard FileManager.default.fileExists(atPath: url.path) else { return .init(current: nil, previous: nil, canRollback: false) }
        let data = try BoundedFileReader.completeData(at: url, maximumBytes: 4096)
        let value = try JSONDecoder().decode(Selection.self, from: data)
        guard value.current.map(ExternalModelAdapters.validComponent) ?? true,
              value.previous.map(ExternalModelAdapters.validComponent) ?? true else { throw ExternalModelAdapters.Failure.invalid }
        return value
    }
    static func layout(_ version: String?, base: ExternalMLXEngine.Layout) throws -> ExternalMLXEngine.Layout {
        guard let version else { return .init(root: base.root, selectionBase: base.root) }
        guard ExternalModelAdapters.validComponent(version) else { throw ExternalModelAdapters.Failure.invalid }
        let root = catalog(for: base).appendingPathComponent(version)
        let values = try root.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
        guard values.isDirectory == true, values.isSymbolicLink != true else { throw ExternalModelAdapters.Failure.invalid }
        return .init(root: root, selectionBase: base.root)
    }
    static func selected(beside base: ExternalMLXEngine.Layout) throws -> ExternalMLXEngine.Layout {
        try layout(selection(for: base).current, base: base)
    }
    static func select(_ version: String?, beside base: ExternalMLXEngine.Layout,
                       expected: Selection) throws {
        _ = try layout(version, base: base)
        guard try selection(for: base) == expected else { throw ExternalModelAdapters.Failure.changed }
        try JSONEncoder().encode(Selection(current: version, previous: expected.current, canRollback: true))
            .write(to: selectionURL(for: base), options: .atomic)
    }
    static func install(beside base: ExternalMLXEngine.Layout,
                        install: (ExternalMLXEngine.Layout) async -> ExternalMLXEngine.InstallationOutcome = {
                            await ExternalMLXEngine.install(into: $0)
                        }) async -> ExternalMLXEngine.InstallationOutcome {
        do {
            let previous = try selection(for: base)
            let version = UUID().uuidString
            let root = catalog(for: base).appendingPathComponent(version)
            try FileManager.default.createDirectory(at: catalog(for: base), withIntermediateDirectories: true)
            let parent = try AppUpdateDirectory(catalog(for: base))
            try AppOwnedInstallationDirectory.recover(in: parent, kind: "engine",
                preserving: Set([previous.current, previous.previous].compactMap { $0 }),
                eligible: { UUID(uuidString: $0) != nil })
            let owned = try AppOwnedInstallationDirectory(parent: parent, name: version, kind: "engine")
            defer {
                if let selected = try? selection(for: base), selected.current != version, selected.previous != version {
                    try? owned.discard()
                }
            }
            // Do not move a venv after installation: its interpreter and scripts
            // are bound to this permanent version path.
            let result = await install(.init(root: root))
            if case .installed(let description) = result {
                try Task.checkCancellation()
                guard let fingerprint = description.environmentFingerprint,
                      StableDigest.isSHA256Digest(fingerprint) else { throw ExternalModelAdapters.Failure.invalid }
                try JSONEncoder().encode(description).write(to: root.appendingPathComponent("llmmini-engine-receipt.json"), options: .atomic)
                try select(version, beside: base, expected: previous)
                try owned.commit()
            }
            return result
        } catch { return .failed(error.localizedDescription) }
    }
    static func rollback(beside base: ExternalMLXEngine.Layout,
                         describe: (ExternalMLXEngine.Layout) async -> ExternalMLXEngine.Status = {
                             await ExternalMLXEngine.status(of: $0)
                         }) async throws {
        let active = try selection(for: base)
        guard active.canRollback else { throw ExternalModelAdapters.Failure.invalid }
        let previous = try layout(active.previous, base: base)
        guard case .installed = await describe(previous) else { throw ExternalModelAdapters.Failure.invalid }
        try Task.checkCancellation()
        try select(active.previous, beside: base, expected: active)
    }
}
