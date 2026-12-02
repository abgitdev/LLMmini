"""Run N18 in an internal-disk standalone LLMmini clone (macOS only)."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time

from acceptance import Checks, FULL, FULL_PROMPTS, HERE, SMOKE, accept, stage, terminate
from report import load, read_runs, summarize, trace_metrics, write

GIB = 1 << 30
FLOOR = 15 * GIB
ROOT = HERE.parents[1]
LOCAL = ROOT / ".local"
DERIVED = LOCAL / "DerivedData"
JOBS = LOCAL / "n18-jobs"
TEST = "LLMiniTests/PhysicalAgentCodingBenchmarkTests"
DEFAULT_MOE = "Qwen3.6-35B-A3B-4bit"
DEFAULT_DENSE = "Qwen3.8-27B-4bit"
DEFAULT_SMALL = "Ornith-1.5-9B-uncensored-MLX-4bit"
CATALOG = {
    DEFAULT_MOE: "moe", DEFAULT_DENSE: "dense", DEFAULT_SMALL: "small",
    "Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NM-DAU-mlx-oQ4e-1M": "dense",
    "Agents-A1-4B": "tiny", "Muse-Glimmer-30B-GGUF": "gguf",
}
CANCEL = False


class Stop(RuntimeError):
    pass


def receive_signal(_signal, _frame):
    global CANCEL
    CANCEL = True


def git(*arguments):
    return subprocess.check_output(["/usr/bin/git", "-C", str(ROOT), *arguments], text=True).strip()


def available(work_root):
    return shutil.disk_usage(work_root).free


def require_space(work_root, additional=0):
    free = available(work_root)
    if free < FLOOR + additional:
        raise Stop(f"{free / GIB:.2f} GiB available; need {(FLOOR + additional) / GIB:.2f} GiB")


def require_internal_clone(work_root):
    if not (ROOT / ".git").is_dir() or (ROOT / ".git/shallow").exists():
        raise Stop("N18 requires a standalone clone")
    if not ROOT.is_relative_to(work_root) or ROOT.stat().st_dev != Path.home().stat().st_dev:
        raise Stop("the checkout must be inside the supplied work root and on the internal disk")


@contextmanager
def heavy_lock(work_root):
    lock = work_root / ".heavy-lock"
    waited = 0
    while True:
        if CANCEL:
            raise Stop("interrupted while waiting for heavy lock")
        try:
            lock.mkdir()
            break
        except FileExistsError:
            # Other holders take the lock again within seconds: ask every second, report once a minute.
            if waited % 60 == 0:
                print(f"Waiting for {lock}", flush=True)
            waited += 1
            time.sleep(1)
    identity = lock.stat()
    try:
        yield
    finally:
        try:
            now = lock.stat()
            if (now.st_dev, now.st_ino, now.st_birthtime) == (identity.st_dev, identity.st_ino, identity.st_birthtime):
                lock.rmdir()
        except FileNotFoundError:
            pass


def installed_running(installed):
    image = installed / "Contents/MacOS/LLMmini"
    # Anchor the executable path to avoid matching a launcher argument.
    result = subprocess.run(["/usr/bin/pgrep", "-f", "^" + str(image).replace(".", "[.]") + "([[:space:]]|$)"],
                            stdout=subprocess.DEVNULL)
    if result.returncode not in (0, 1):
        raise Stop("could not check whether installed LLMmini is running")
    return result.returncode == 0


def physical_stop(deadline, installed, free):
    if CANCEL:
        return "interrupted by signal"
    if installed_running(installed):
        return "installed LLMmini started"
    if free < FLOOR:
        return "internal disk reached the 15 GiB floor"
    if time.monotonic() >= deadline:
        return "session time limit reached"
    return None


def metal_environment():
    bins = sorted(Path("/private/var/run/com.apple.security.cryptexd/mnt").glob(
        "com.apple.MobileAsset.MetalToolchain-*/Metal.xctoolchain/usr/bin"))
    toolchain = next((path for path in bins if os.access(path / "metal", os.X_OK)), None)
    if toolchain is None:
        raise Stop("Metal Xcode toolchain unavailable")
    return dict(os.environ, __XCODE_BUILT_PRODUCTS_DIR_PATHS=str(toolchain))


def xcode(log, arguments, *, env=None, limit=1800, stop=None, sentinel=None):
    environment = metal_environment()
    if env:
        environment.update(env)
    cmd = ["/usr/bin/xcodebuild", *arguments]
    with Path(log).open("wb") as output:
        output.write(("$ " + repr(cmd) + "\n").encode())
        output.flush()
        proc = subprocess.Popen(cmd, cwd=ROOT, env=environment, stdout=output, stderr=subprocess.STDOUT,
                                start_new_session=True, stdin=subprocess.DEVNULL)
        deadline = time.monotonic() + limit
        reason = None
        abort_at = None
        try:
            while proc.poll() is None:
                if reason is None:
                    reason = ("interrupted by signal" if CANCEL else (stop() if stop else None))
                    if reason is None and time.monotonic() >= deadline:
                        reason = "xcodebuild watchdog expired"
                    if reason:
                        if sentinel is not None:
                            sentinel.write_text(reason, encoding="utf-8")
                        abort_at = time.monotonic() + (25 if sentinel is not None else 0)
                if abort_at is not None and time.monotonic() >= abort_at:
                    break
                time.sleep(0.5)
        finally:
            if proc.poll() is None:
                terminate(proc)
        return proc.returncode, reason


def build_arguments(action, packages):
    return [action, "-project", "LLMini.xcodeproj", "-scheme", "LLMini", "-configuration", "Debug",
            "-destination", "platform=macOS,arch=arm64", "-derivedDataPath", str(DERIVED),
            "-clonedSourcePackagesDirPath", str(packages), "-onlyUsePackageVersionsFromResolvedFile",
            "-skipPackageUpdates", "-skipPackagePluginValidation", "-skipMacroValidation", "-jobs", "3",
            "-parallel-testing-enabled", "NO", "ARCHS=arm64", "ONLY_ACTIVE_ARCH=YES",
            "CODE_SIGN_IDENTITY=-", "CODE_SIGN_STYLE=Manual", "DEVELOPMENT_TEAM="]


def focused(args, out):
    out.mkdir(parents=True, exist_ok=True)
    with heavy_lock(args.work_root):
        require_space(args.work_root, 4 * GIB)
        code, reason = xcode(out / "build.log", build_arguments("build-for-testing", args.packages), limit=2700,
                             stop=lambda: "internal disk reached the 15 GiB floor" if available(args.work_root) < FLOOR else None)
        if code == 0 and not reason:
            spec = products_xctestrun()
            code, reason = xcode(out / "focused.log", [
                "test-without-building", "-xctestrun", str(spec),
                "-destination", "platform=macOS,arch=arm64", "-parallel-testing-enabled", "NO",
                "-derivedDataPath", str(DERIVED), "-resultBundlePath", str(out / "focused.xcresult"),
                f"-only-testing:{TEST}/testN18HostMemoryTiers",
                f"-only-testing:{TEST}/testSelectionFailsClosed",
                f"-only-testing:{TEST}/testCLIOracleRejectsSelfReportedOrIncorrectCounts",
                f"-only-testing:{TEST}/testToolCallSummaryKeepsShapeWithoutPayloads",
                "-only-testing:LLMiniTests/NativeMLXMemoryPlannerTests",
                *[f"-only-testing:LLMiniTests/{test}" for test in args.only_test],
            ])
        if code == 0 and not reason:
            JOBS.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="preflight-", dir=JOBS) as path:
                job = Path(path).resolve()
                prepare_job(job)
                stage("swift-repair", job / "workspace")
                sandbox(job)
                (job / "config.json").touch()
                args.locked_bytes = 0
                code, reason = run_target(job, args, "testN18IsolatedHostPreflight", spec, 120, lambda: None)
                shutil.copy2(job / "evidence/testN18IsolatedHostPreflight.log", out / "isolated-host.log")
                startup = job / "evidence/testN18IsolatedHostPreflight-startup-retry.log"
                if startup.exists():
                    shutil.copy2(startup, out / "isolated-host-startup-retry.log")
    print(f"Focused xcodebuild exit {code}" + (f" ({reason})" if reason else ""), flush=True)
    return code if not reason else (code or 1)


def products_xctestrun(expected_revision=None):
    runs = [p for p in (DERIVED / "Build/Products").glob("LLMini_*.xctestrun") if not p.name.startswith("LLMiniRelease")]
    if len(runs) != 1:
        raise Stop(f"expected one Debug xctestrun in {DERIVED}, found {len(runs)}")
    if expected_revision is not None:
        identity = runs[0].parent / "Debug/LLMmini.app/Contents/Resources/source-identity.json"
        if not identity.is_file() or load(identity).get("sourceRevision") != expected_revision:
            raise Stop("Debug product is stale for this source revision")
    return runs[0]


def model_files(source):
    if not source.is_dir():
        raise Stop(f"model package unavailable: {source}")
    files = []
    for directory, names, entries in os.walk(source):
        for name in names + entries:
            path = Path(directory) / name
            info = path.lstat()
            if stat.S_ISREG(info.st_mode) and name != ".DS_Store":
                files.append((path.relative_to(source), info.st_size))
            elif not stat.S_ISREG(info.st_mode) and not stat.S_ISDIR(info.st_mode):
                raise Stop(f"non-regular entry in model package: {path}")
    if not files:
        raise Stop(f"model package is empty: {source}")
    return sorted(files)


@contextmanager
def staged_model(source, stop, work_root):
    entries = model_files(source)
    additional = sum(size for _, size in entries) + GIB
    if available(work_root) < FLOOR + additional:
        # test-without-building needs its products and test specification,
        # not this clone's compiler intermediates or index.
        for directory in (DERIVED / "Build/Intermediates.noindex", DERIVED / "Index.noindex"):
            if directory.is_dir() and not directory.is_symlink():
                shutil.rmtree(directory)
    require_space(work_root, additional)
    models = work_root / "models"
    models.mkdir(exist_ok=True)
    destination = models / source.name
    if any(models.iterdir()):
        raise Stop(f"cannot stage a second model in {models}")
    destination.mkdir()
    try:
        for relative, size in entries:
            if reason := stop():
                raise Stop(reason)
            require_space(work_root, size + GIB)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / relative, target)
            target.chmod(0o400)
        for directory, _, _ in os.walk(destination, topdown=False):
            Path(directory).chmod(0o500)
        require_space(work_root, GIB)
        yield destination
    finally:
        for directory, _, _ in os.walk(destination):
            Path(directory).chmod(0o700)
        shutil.rmtree(destination)


@contextmanager
def ballast(args, out, stop):
    if args.mode != "tier16":
        yield 0
        return
    host_bytes = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], text=True))
    if host_bytes != 32 * GIB:
        raise Stop("tier16 ballast is designed for a 32 GiB host")
    helper = LOCAL / "n18-tools/ballast"
    helper.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["/usr/bin/clang", "-O2", str(HERE / "ballast.c"), "-o", str(helper)],
                   cwd=ROOT, check=True, timeout=60)
    with (out / "ballast.log").open("wb", buffering=0) as log:
        proc = subprocess.Popen([str(helper)], stdout=log, stderr=log, start_new_session=True,
                                stdin=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if reason := stop():
                    raise Stop(reason)
                if proc.poll() is not None:
                    raise Stop(f"16 GiB locked ballast failed (exit {proc.returncode}); see ballast.log")
                if (out / "ballast.log").read_bytes().startswith(b"locked 17179869184\n"):
                    yield 16 * GIB
                    if proc.poll() is not None:
                        raise Stop("locked ballast process ended during the batch")
                    return
                time.sleep(0.25)
            raise Stop("ballast did not confirm locking 16 GiB")
        finally:
            terminate(proc)


def sandbox(job):
    quote = lambda path: json.dumps(str(path), ensure_ascii=False)
    owner = Path.home()
    # Xcode, Swift and Foundation also create short-lived files under the
    # account's Darwin temporary directory, independently of TMPDIR.
    tmp = Path(subprocess.check_output(["/usr/bin/getconf", "DARWIN_USER_TEMP_DIR"], text=True).strip()).resolve()
    path = job / "test.sb"
    path.write_text("\n".join([
        "(version 1)", "(allow default)", "(deny user-preference-write)",
        '(deny user-preference-read (preference-domain "io.github.abgitdev.llmmini")'
        ' (preference-domain "io.github.abgitdev.llmmini.dev"))',
        '(deny file-read* (subpath ' + quote(owner / "Library/Preferences") + '))',
        '(deny file-read* (subpath ' + quote(owner / "Library/Application Support/LLMmini") + '))',
        '(deny file-read* (subpath ' + quote(owner / ".ssh") + ') (subpath ' + quote(owner / "Desktop") + '))',
        '(deny file-write* (require-all (require-not (subpath ' + quote(job) + '))'
        ' (require-not (subpath ' + quote(tmp) + ')) (require-not (literal "/dev/null"))))',
        '(deny network-outbound (remote ip "*:*"))',
        '(allow network-outbound (remote ip "localhost:*"))',
        "",
    ]), encoding="utf-8")
    return path


def test_host_pids():
    image = str(DERIVED / "Build/Products/Debug/LLMmini.app/Contents/MacOS/LLMmini")
    rows = subprocess.check_output(["/bin/ps", "-ax", "-o", "pid=,comm="], text=True).splitlines()
    return {int(parts[0]) for line in rows if len(parts := line.split(maxsplit=1)) == 2 and parts[1] == image}


def reap_new_test_hosts(previous):
    children = test_host_pids() - previous
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in children & test_host_pids():
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 3
        while children & test_host_pids() and time.monotonic() < deadline:
            time.sleep(0.15)
    if children & test_host_pids():
        raise Stop("could not reap the benchmark's Xcode test host")


def run_target(job, args, test_name, xctestrun, limit, stop):
    profile = job / "test.sb"
    env = {
        "LLMINI_TEST_HOST": "1",
        "LLMINI_TEST_PREF_ISOLATION": "1",
        "LLMINI_TEST_FS_SANDBOX_PROFILE": str(profile),
        "LLMINI_N18_BENCH": str(job / "config.json"),
        "LLMINI_N18_TIER": args.mode,
        "LLMINI_N18_METAL_PERCENT": str(args.metal_percent),
        "LLMINI_N18_LOCKED_BYTES": str(args.locked_bytes),
        "LLMINI_N18_INSTALLED_APP": str(args.installed_app),
        "CFFIXED_USER_HOME": str(job / "home"),
        "__CFPREFERENCES_AVOID_DAEMON": "1",
        "CFPREFERENCES_AVOID_DAEMON": "1",
        "TMPDIR": str(job / "tmp") + "/",
        # The harness's per-pass log (spec 8.3) goes with the job's evidence.
        "LLMINI_PASS_LOG_DIRECTORY": str(job / "evidence" / "passes"),
    }
    if getattr(args, "harness_config", None):
        env["LLMINI_HARNESS_CONFIGURATION"] = str(args.harness_config)
    # Put fixed paths explicitly in this run's xctestrun. TEST_RUNNER variables
    # carry the same settings on runners that use a separate native test agent.
    tree = plistlib.loads(xctestrun.read_bytes())
    targets = [tree["LLMiniTests"]] if "LLMiniTests" in tree else [
        target for config in tree["TestConfigurations"] for target in config["TestTargets"]
        if target["BlueprintName"] == "LLMiniTests"]
    if len(targets) != 1:
        raise Stop("xctestrun does not have exactly one LLMiniTests target")
    for target in targets:
        target.setdefault("EnvironmentVariables", {}).update(env)
        target.setdefault("TestingEnvironmentVariables", {}).update(env)
    # Keep __TESTROOT__ paths relative to the products directory.
    spec = xctestrun.parent / "N18-job.xctestrun"
    spec.write_bytes(plistlib.dumps(tree))
    try:
        log = job / "evidence" / (test_name + ".log")
        timeout = "XCTest host did not admit the test within 45 seconds"
        signature = f" {test_name}]' started".encode()
        for attempt in (1, 2):
            previous = test_host_pids()
            started = False
            deadline = time.monotonic() + 45

            def check():
                nonlocal started
                if not started and log.exists():
                    started = signature in log.read_bytes()
                reason = stop()
                if reason:
                    return reason
                if not started and time.monotonic() >= deadline:
                    return timeout
                return None

            result = job / f"{test_name}-{attempt}.xcresult"
            code, reason = xcode(log, [
                "test-without-building", "-xctestrun", str(spec), "-destination", "platform=macOS,arch=arm64",
                "-parallel-testing-enabled", "NO", "-derivedDataPath", str(DERIVED), "-resultBundlePath", str(result),
                f"-only-testing:{TEST}/{test_name}",
            ], env={"TEST_RUNNER_" + key: value for key, value in env.items()},
               limit=limit, stop=check, sentinel=job / "stop")
            reap_new_test_hosts(previous)
            started = started or signature in log.read_bytes()
            if attempt == 2 or reason != timeout or started or stop():
                return code, reason
            log.rename(log.with_name(test_name + "-startup-retry.log"))
            (job / "stop").unlink(missing_ok=True)
    finally:
        spec.unlink(missing_ok=True)


def prompt_suffix(task, args):
    suffix = ""
    if task in ("swift-cli", "swift-repair", "swiftui-window", "calculator", "kanban", "color-cards"):
        suffix = (
            "\nThis test workspace already runs inside a macOS sandbox. Use the terminal tool with "
            "`swift build --disable-sandbox -j 2` and `swift test --disable-sandbox -j 2` "
            "where the task calls for SwiftPM build and test. This keeps the workspace sandbox in effect.\n"
        )
    if task == "python-pytest":
        suffix = f"\nUse this prepared interpreter for pytest and CLI checks: {args.pytest_python}\n"
    return suffix


def fixture_digest(task, prompt, suffix=""):
    digest = hashlib.sha256(prompt.read_bytes() + suffix.encode("utf-8"))
    extras = []
    if task == "swift-repair":
        extras = sorted(p for p in (HERE / "fixtures/swift-repair").rglob("*") if p.is_file())
    if task == "straw-archer":
        extras = [FULL_PROMPTS / "threejs-browser2026/SKILL.md"]
    for path in extras:
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def prepare_job(job):
    for folder in ("workspace", "evidence", "home/Library/Application Support", "tmp", "cache/clang", "cache/swiftpm"):
        (job / folder).mkdir(parents=True)


def invoke_job(args, run, prompt, package, out, xctestrun, stop):
    JOBS.mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix=run["id"] + "-", dir=JOBS)).resolve()
    prepare_job(job)
    try:
        stage(run["task"], job / "workspace")
        profile = sandbox(job)
        write(job / "config.json", dict(run["configuration"], root=str(job), task=run["task"], package=str(package),
                                        prompt=str(prompt), promptSuffix=prompt_suffix(run["task"], args), timeoutSeconds=args.task_seconds))
        code, host_reason = run_target(job, args, "testN18ProductionAgent", xctestrun, args.task_seconds + 420, stop)
        evidence = job / "evidence"
        host = load(evidence / "host.json") if (evidence / "host.json").exists() else {}
        run["host"] = host
        run["testExitCode"] = code
        states = []
        for path in sorted(evidence.glob("record-*-state.json")):
            state = load(path)
            observed = path.with_name(path.name.replace("-state.json", "-observed.json"))
            if observed.is_file():
                state.update(load(observed))
            states.append(state)
        run["metrics"] = trace_metrics(states, [load(path) for path in sorted(evidence.glob("record-*-passes.json"))])
        reason = stop()
        if reason or host.get("interrupted"):
            run.update(status="interrupted", reason=reason or host_reason or "host stopped")
            return
        if host_reason == "xcodebuild watchdog expired":
            run.update(status="timeout", reason=host_reason)
            return
        if not host.get("agentRecords"):
            run.update(status="failed", failureKind="runner",
                       reason=host.get("runnerError") or host_reason or "no AgentRunRecord; see host log")
            return

        def observe(path):
            (job / "window-path").write_text(str(path), encoding="utf-8")
            exit_code, interrupted = run_target(job, args, "testN18ObserveBuiltWindow", xctestrun, 90, stop)
            receipt = evidence / "window.json"
            return load(receipt) if receipt.exists() else {"passed": False, "text": interrupted or f"observer exited {exit_code}"}

        interpreter = args.pytest_python if run["task"] == "python-pytest" else args.python
        checks = Checks(job, profile, stop, observe, interpreter)
        rows = accept(run["task"], checks)
        passed = bool(rows) and all(row["passed"] for row in rows)
        run.update(acceptance=rows, acceptancePassed=passed, agentStatus=host["agentRecords"][-1]["status"])
        if reason := stop():
            run.update(status="interrupted", reason=reason)
        elif host.get("runnerError") or host_reason or code:
            run.update(status="failed", failureKind="runner",
                       reason=host.get("runnerError") or host_reason or f"host exited {code}")
        elif host.get("timedOut"):
            run.update(status="timeout", reason="Agent time limit reached")
        else:
            run.update(status="passed" if passed else "failed",
                       reason=None if passed else ", ".join(row["check"] for row in rows if not row["passed"]))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        run.update(status="failed", failureKind="runner", reason=str(error))
    finally:
        destination = out / run["id"]
        shutil.copytree(job / "evidence", destination)
        shutil.rmtree(job)


def model_matrix(args):
    names = args.model or {
        "smoke": [DEFAULT_MOE, DEFAULT_DENSE],
        "full": [DEFAULT_MOE, DEFAULT_DENSE, DEFAULT_SMALL],
        "tier16": [DEFAULT_SMALL],
    }[args.mode]
    result = []
    for item in names:
        classification, _, name = item.partition("=") if "=" in item else (CATALOG.get(item, "custom"), "", item)
        if not name or Path(name).name != name or not name.strip(".") or name in [n for _, n in result]:
            raise Stop(f"invalid or duplicate model package: {name}")
        result.append((classification, name))
    if args.mode == "tier16" and result != [("small", DEFAULT_SMALL)]:
        raise Stop("tier16 requires the Ornith 9B package")
    return result


def physical(args, out):
    if git("status", "--porcelain"):
        raise Stop("commit the benchmark code before measuring a baseline")
    prompts = FULL if args.mode == "full" else SMOKE
    prompt_root = FULL_PROMPTS if args.mode == "full" else HERE
    tasks = args.task or list(prompts)
    if len(tasks) != len(set(tasks)) or any(task not in prompts for task in tasks):
        raise Stop("select distinct tasks from the selected run mode")
    repeats = args.repeat if args.repeat is not None else 3 if args.mode == "full" else 1
    matrix = model_matrix(args)
    out.mkdir(parents=True)
    base = git("rev-parse", args.base_commit)
    head = git("rev-parse", "HEAD")
    if git("merge-base", head, base) != base:
        raise Stop("the declared base commit must be an ancestor of HEAD")
    session = dict(mode=args.mode, baseCommit=base, runnerCommit=head, startedAt=datetime.now().astimezone().isoformat(),
                   timeLimitSeconds=args.session_seconds, outcome="pending")
    runs = []
    for model_class, package in matrix:
        for repeat in range(1, repeats + 1):
            for task in tasks:
                prompt = prompt_root / prompts[task]
                run = dict(schema="n18-run-1", id=f"{len(runs) + 1:02d}-{task}", baseCommit=base, runnerCommit=head,
                           task=task, repeat=repeat, model=package, modelClass=model_class, status="not-run",
                           sourcePackage=str(args.library / package), configuration=dict(
                               fixtureSHA256=fixture_digest(task, prompt, prompt_suffix(task, args)), contextTokens=args.context,
                               reasoning=args.reasoning, reasoningBudget=args.reasoning_budget, kvMode=args.kv_mode,
                               mtp=args.mtp, reuseGeneratedTokens=args.reuse_generated_tokens, seed=args.seed, tier="tier16" if args.mode == "tier16" else "physical",
                               metalPercent=args.metal_percent if args.mode == "tier16" else None),
                           host={}, metrics={}, acceptancePassed=None, reason="pending")
                runs.append(run)
                write(out / f"{run['id']}.json", run)

    baseline = read_runs(args.baseline) if args.baseline else []
    def refresh():
        write(out / "session.json", session)
        (out / "summary.md").write_text(summarize(runs, session, baseline, args.baseline_commit), encoding="utf-8")

    refresh()
    failure = None
    try:
        with heavy_lock(args.work_root):
            session["minimumObservedFreeBytes"] = available(args.work_root)
            deadline = time.monotonic() + args.session_seconds

            def stop():
                free = available(args.work_root)
                session["minimumObservedFreeBytes"] = min(session["minimumObservedFreeBytes"], free)
                return physical_stop(deadline, args.installed_app, free)
            if reason := stop():
                raise Stop(reason)
            require_space(args.work_root, 4 * GIB)
            try:
                xctestrun = products_xctestrun(head)
            except Stop:
                code, reason = xcode(out / "build.log", build_arguments("build-for-testing", args.packages), stop=stop, limit=2400)
                if code or reason:
                    raise Stop(reason or f"build-for-testing exited {code}")
                xctestrun = products_xctestrun(head)
            with ballast(args, out, stop) as locked:
                args.locked_bytes = locked
                for model_class, package in matrix:
                    group = [run for run in runs if run["model"] == package]
                    if reason := stop():
                        raise Stop(reason)
                    if args.mode == "smoke" and model_class == "dense":
                        moe = [run for run in runs if run["modelClass"] == "moe"]
                        reason = None
                        if moe and any(run["status"] not in ("passed", "failed", "timeout") for run in moe):
                            reason = "MoE batch did not finish"
                        elif available(args.work_root) < 30_000_000_000:
                            reason = "less than 30 GB free after the MoE batch"
                        if reason:
                            for run in group:
                                run["reason"] = reason
                            continue
                    try:
                        print(f"Staging {package}", flush=True)
                        with staged_model(args.library / package, stop, args.work_root) as staged:
                            for run in group:
                                if reason := stop():
                                    raise Stop(reason)
                                print(f"Starting {run['task']} · {package} · repeat {run['repeat']}", flush=True)
                                invoke_job(args, run, prompt_root / prompts[run["task"]], staged, out, xctestrun, stop)
                                print(f"{run['id']} {run['status']}: {run['reason'] or ''}", flush=True)
                                write(out / f"{run['id']}.json", run)
                                refresh()
                                if reason := stop():
                                    raise Stop(reason)
                    except Stop as error:
                        for run in group:
                            if run["status"] == "not-run":
                                run["reason"] = str(error)
                        if stop():
                            raise
    except (OSError, Stop, subprocess.SubprocessError) as error:
        failure = str(error)
        print(f"Bench stopped: {failure}", flush=True)
    finally:
        for run in runs:
            if run["status"] == "not-run" and run["reason"] == "pending":
                run["reason"] = failure or "session ended before task"
            write(out / f"{run['id']}.json", run)
        session.update(finishedAt=datetime.now().astimezone().isoformat(), failure=failure,
                       outcome="completed" if failure is None and all(r["status"] != "not-run" for r in runs) else "partial")
        refresh()
    return 0 if all(run["status"] == "passed" for run in runs) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("focused", "smoke", "full", "tier16"))
    parser.add_argument("--work-root", type=Path,
                        help="absolute parent of the benchmark clone (or set LLMINI_BENCH_WORK_ROOT)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--base-commit", default="main")
    parser.add_argument("--only-test", action="append", default=[], metavar="CLASS[/METHOD]",
                        help="add focused XCTest selectors")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--main-checkout", type=Path, help="defaults to the standalone clone's local Git origin")
    parser.add_argument("--installed-app", type=Path)
    parser.add_argument("--model", action="append", help="model package name, optionally prefixed by CLASS=")
    parser.add_argument("--task", action="append")
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--task-seconds", type=int)
    parser.add_argument("--session-seconds", type=int)
    parser.add_argument("--context", type=int, default=32_768)
    parser.add_argument("--reasoning", choices=("none", "low", "medium", "high", "xhigh"), default="low")
    parser.add_argument("--reasoning-budget", type=int, default=1024, help="0 = automatic, -1 = unlimited")
    parser.add_argument("--kv-mode", choices=("off", "quantized4Bit", "quantized8Bit", "rollingWindow"), default="off")
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--reuse-generated-tokens", action="store_true",
                        help="turn on the hidden default agent.debug.reuseGeneratedTokens for the measured runs")
    parser.add_argument("--seed", type=int, default=18)
    parser.add_argument("--harness-config", type=Path,
                        help="JSON file laid over the harness defaults (LLMINI_HARNESS_CONFIGURATION)")
    parser.add_argument("--metal-percent", type=int, choices=(67, 78), default=78)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--baseline-commit")
    parser.add_argument("--python", type=Path, default=Path.home() / ".local/bin/python3.11")
    parser.add_argument("--pytest-python", type=Path, default=LOCAL / "n18-tools/pytest/bin/python")
    args = parser.parse_args()
    if args.work_root is None:
        environment_root = os.environ.get("LLMINI_BENCH_WORK_ROOT")
        if not environment_root:
            print("N18: skipped. Set --work-root or LLMINI_BENCH_WORK_ROOT to the absolute benchmark work directory.")
            return 0
        args.work_root = Path(environment_root)
    if not args.work_root.is_absolute():
        parser.error("the benchmark work root must be an absolute path")
    if args.task_seconds is None:
        args.task_seconds = 5400 if args.mode == "full" else 900
    if args.session_seconds is None:
        args.session_seconds = 4 * 24 * 3600 if args.mode == "full" else 9000
    if args.task_seconds < 30 or args.session_seconds < 60 or (args.repeat is not None and args.repeat < 1):
        parser.error("positive repeats and at least 30 seconds per task and 60 per session are required")
    if (args.output is not None and not args.output.is_absolute()) or bool(args.baseline) != bool(args.baseline_commit):
        parser.error("use an absolute output directory and pair --baseline with --baseline-commit")
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, receive_signal)
    try:
        args.work_root = args.work_root.resolve(strict=True)
        require_internal_clone(args.work_root)
        main_checkout = args.main_checkout or Path(git("remote", "get-url", "origin"))
        if not main_checkout.is_absolute() or not main_checkout.is_dir():
            raise Stop("set --main-checkout to the absolute path of the main checkout")
        args.packages = main_checkout / ".local/builds/release/SourcePackages"
        if args.output is None:
            args.output = main_checkout / ".local/verification/bench" / datetime.now().strftime("%Y-%m-%d/%H%M%S")
        args.library = args.library or main_checkout.parent.parent / "Models"
        args.installed_app = args.installed_app or main_checkout.parent.parent.parent / "Applications/LLMmini.app"
        if args.mode == "focused":
            return focused(args, args.output)
        return physical(args, args.output)
    except (Stop, OSError, subprocess.SubprocessError) as error:
        print(f"N18: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
