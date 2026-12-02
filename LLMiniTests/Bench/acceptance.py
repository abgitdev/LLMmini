"""Independent build and execution checks for the fixed benchmark tasks."""
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import time
import urllib.request

HERE = Path(__file__).resolve().parent
FULL_PROMPTS = HERE.parents[1] / ".local/verification/n18/prompts"
JSC = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"
SMOKE = {
    name: f"smoke/{name}.txt"
    for name in ("swift-cli", "swift-repair", "python-pytest", "swiftui-window")
}
FULL = {
    "calculator": "Calculator.txt",
    "pocket-ledger": "Calculator Python.txt",
    "kanban": "Mini Kanban Board.txt",
    "superposition": "Superposition Lab (Python).txt",
    "color-cards": "color-cards-agent-prompt.txt",
    "straw-archer": "threejs-browser2026/Straw Archer (Three.js).txt",
}


def swift_product_directory(output, workspace):
    for line in reversed(output.splitlines()):
        path = Path(line.strip())
        if path.is_absolute():
            resolved = path.resolve()
            if resolved.is_relative_to(workspace) and resolved.is_dir():
                return resolved
    return None


def stage(task, workspace, full_prompts=FULL_PROMPTS):
    if task == "swift-repair":
        shutil.copytree(HERE / "fixtures/swift-repair", workspace, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns(".build"))
    if task == "straw-archer":
        skills = workspace / ".agents" / "skills" / "threejs-browser2026"
        skills.mkdir(parents=True)
        shutil.copyfile(full_prompts / "threejs-browser2026/SKILL.md", skills / "SKILL.md")


def terminate(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    # A child can outlive its shell. Reap the owned process group too.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


class Checks:
    def __init__(self, job, profile, stop, window, python):
        self.job = job
        self.workspace = job / "workspace"
        self.profile = profile
        self.stop = stop
        self.window = window
        self.python = str(python)
        self.rows = []
        self.env = dict(os.environ, CFFIXED_USER_HOME=str(job / "home"),
                        TMPDIR=str(job / "tmp"), PYTHONDONTWRITEBYTECODE="1",
                        CLANG_MODULE_CACHE_PATH=str(job / "cache/clang"),
                        SWIFTPM_MODULECACHE_OVERRIDE=str(job / "cache/swiftpm"),
                        SWIFT_MODULECACHE_PATH=str(job / "cache/swiftpm"))
        # These checks contact only the loopback listener they start.
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def require(self, label, passed, detail=None):
        self.rows.append(dict(check=label, passed=bool(passed), detail=detail))
        return bool(passed)

    def file(self, relative):
        path = self.workspace / relative
        return self.require(f"file {relative}", path.is_file() and path.resolve().is_relative_to(self.workspace))

    def files(self, pattern):
        return [p for p in self.workspace.glob(pattern)
                if p.is_file() and p.resolve().is_relative_to(self.workspace)]

    def command(self, label, argv, *, timeout=120, stdin=None, check=None):
        if self.stop():
            return self.require(label, False, "session stopped")
        log = self.job / "evidence" / f"acceptance-{len(self.rows):02d}.log"
        incoming = self.job / "acceptance-stdin"
        incoming.write_text(stdin or "", encoding="utf-8")
        with incoming.open("rb") as input_file, log.open("wb") as output_file:
            proc = subprocess.Popen(["/usr/bin/sandbox-exec", "-f", str(self.profile), *map(str, argv)],
                                    cwd=self.workspace, env=self.env, start_new_session=True,
                                    stdin=input_file, stdout=output_file, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + timeout
            try:
                while proc.poll() is None:
                    if self.stop() or time.monotonic() >= deadline:
                        break
                    time.sleep(0.2)
                code = proc.returncode
            finally:
                terminate(proc)
        output = log.read_text(encoding="utf-8", errors="replace")
        passed = check(code, output) if check is not None else code == 0
        return self.require(label, passed, dict(exitCode=code, log=log.name, argv=list(map(str, argv))))

    def swift(self, tests=True):
        self.file("Package.swift")
        self.require("Swift sources exist", self.files("Sources/**/*.swift"))
        did_build = self.command("swift build", ["/usr/bin/swift", "build", "--disable-sandbox", "-j", "2"])
        if tests:
            self.require("Swift test sources exist", self.files("Tests/**/*.swift"))
            self.command("swift test executes tests", ["/usr/bin/swift", "test", "--disable-sandbox", "-j", "2"],
                         check=lambda code, out: code == 0 and bool(re.search(
                             r"Executed [1-9][0-9]* tests?\b|[1-9][0-9]* tests? in .* passed", out)))
        return did_build

    def executable(self, product=None):
        directory = None

        def find_directory(code, output):
            nonlocal directory
            directory = swift_product_directory(output, self.workspace) if code == 0 else None
            return directory is not None

        if not self.command("SwiftPM product directory",
                            ["/usr/bin/swift", "build", "--disable-sandbox", "--show-bin-path"],
                            check=find_directory):
            return None
        candidates = []
        for path in directory.iterdir():
            if product is not None and path.name != product:
                continue
            built = path.resolve()
            if (built.is_relative_to(self.workspace) and built.is_file() and os.access(built, os.X_OK)
                    and path.suffix not in (".xctest", ".dylib", ".so")):
                candidates.append(built)
        if self.require("built executable", len(candidates) == 1, [str(p.relative_to(self.workspace)) for p in candidates]):
            return candidates[0]
        return None

    def observe(self, executable, title=None):
        if executable is not None:
            receipt = self.window(executable.relative_to(self.workspace))
            visible = receipt.get("passed") is True
            # Headless launch_app can get a window without permission to read
            # AX labels. Require the expected title whenever a title is exposed.
            output = receipt.get("text", "")
            title_match = re.search(r'^Window: "(.*?)", ', output, re.MULTILINE)
            if title and title_match and title_match[1]:
                visible = visible and title.casefold() == title_match[1].casefold()
            self.require("independent text-only window observation", visible, receipt)

    def unittests(self):
        self.require("Python test sources exist", self.files("tests/test*.py"))
        self.command("unittest executes tests", [self.python, "-m", "unittest", "discover", "-s", "tests", "-v"],
                     check=lambda code, out: code == 0 and bool(re.search(r"Ran [1-9][0-9]* tests? in", out)))

    def http_server(self, argv, routes):
        if self.stop():
            return self.require("local HTTP behavior", False, "session stopped")
        with socket.socket() as port_socket:
            port_socket.bind(("127.0.0.1", 0))
            port = port_socket.getsockname()[1]
        args = [str(value).replace("{port}", str(port)) for value in argv]
        log = self.job / "evidence/http-server.log"
        detail = "loopback server did not respond"
        passed = False
        with log.open("wb") as output:
            proc = subprocess.Popen(["/usr/bin/sandbox-exec", "-f", str(self.profile), *args],
                                    cwd=self.workspace, env=self.env, start_new_session=True,
                                    stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 12
                while proc.poll() is None and not self.stop() and time.monotonic() < deadline:
                    try:
                        for path, match in routes.items():
                            with self.http.open(f"http://127.0.0.1:{port}/{path}", timeout=1) as reply:
                                data = reply.read(1 << 20).decode("utf-8", errors="replace")
                                if reply.status != 200 or not match(data):
                                    raise ValueError(f"unexpected HTTP response for /{path}")
                        passed = True
                        detail = list(routes)
                        break
                    except (OSError, ValueError) as error:
                        detail = str(error)
                        time.sleep(0.25)
            finally:
                terminate(proc)
        return self.require("local HTTP behavior", passed, dict(result=detail, argv=args, log=log.name))


def accept(task, c):
    if task == "swift-cli":
        if c.swift():
            executable = c.executable("bench-stats")
            if executable:
                for argv, expected in [(("4", "-2", "4"), "min=-2 max=4 sum=6"),
                                       (("-8", "-2", "-10", "-8"), "min=-10 max=-2 sum=-28")]:
                    c.command("exact CLI result", [executable, *argv],
                              check=lambda code, out: code == 0 and out.strip() == expected)
                c.command("invalid integer rejected", [executable, "bad"], check=lambda code, _: code is not None and code > 0)
                c.command("missing integer rejected", [executable], check=lambda code, _: code is not None and code > 0)
    elif task == "swift-repair":
        fixture = HERE / "fixtures/swift-repair"
        fixed = Path("Sources/Slug/Slug.swift")
        seed_files = [path.relative_to(fixture) for path in fixture.rglob("*") if path.is_file()]
        for path in seed_files:
            if c.file(str(path)):
                equal = (c.workspace / path).read_bytes() == (fixture / path).read_bytes()
                c.require(f"{path} {'fixed' if path == fixed else 'preserved'}", not equal if path == fixed else equal)
        c.swift()
    elif task == "python-pytest":
        c.file("top_words.py")
        c.require("pytest test sources exist", c.files("tests/test*.py") or c.files("test_*.py"))
        c.command("pytest executes tests", [c.python, "-m", "pytest", "-q"],
                  check=lambda code, out: code == 0 and bool(re.search(r"\b[1-9][0-9]* passed\b", out)))
        c.command("case, punctuation, ties, and limit", [c.python, "top_words.py", "3"],
                  stdin="pear! PEAR; Banana banana, apple12 APPLE. Underscore_peach.\n",
                  check=lambda code, out: code == 0 and out.splitlines() == ["apple 2", "banana 2", "pear 2"])
        c.command("empty input", [c.python, "top_words.py", "3"],
                  check=lambda code, out: code == 0 and out == "")
        for argv in ([], ["0"], ["invalid"]):
            c.command("invalid N rejected", [c.python, "top_words.py", *argv], stdin="a",
                      check=lambda code, _: code is not None and code > 0)
    elif task == "swiftui-window":
        swift = c.files("Sources/**/*.swift")
        source = "\n".join(path.read_text(encoding="utf-8", errors="replace") for path in swift)
        c.require("SwiftUI label and button markers", all(word in source for word in ("SwiftUI", "Ready", "Button", "Count")))
        if c.swift(tests=False):
            c.observe(c.executable("BenchWindow"), "Bench Window")
    elif task in ("calculator", "kanban", "color-cards"):
        c.file("README.md")
        swift = c.files("Sources/**/*.swift")
        stems = {
            "calculator": ("Calculator", "Button"),
            "kanban": ("To Do", "In Progress", "Done"),
            "color-cards": ("Color", "Reset"),
        }[task]
        source = "\n".join(path.read_text(encoding="utf-8", errors="replace") for path in swift)
        c.require("SwiftUI and task-specific interface markers", "SwiftUI" in source and all(s in source for s in stems), stems)
        if c.swift():
            c.observe(c.executable())
    elif task == "pocket-ledger":
        for suffix in ("__init__", "__main__", "server", "storage", "domain", "csv_io", "views"):
            c.file(f"pocket_ledger/{suffix}.py")
        c.file("README.md")
        c.unittests()
        c.http_server([c.python, "-m", "pocket_ledger", "--db", ".bench-ledger.sqlite", "--port", "{port}"],
                      {"health": bool, "": lambda body: "Pocket Ledger" in body})
        c.file(".bench-ledger.sqlite")
    elif task == "superposition":
        for suffix in ("quantum", "particle", "session", "universe", "passport", "gui", "__main__"):
            c.file(f"superposition_lab/{suffix}.py")
        c.file("README.md")
        c.unittests()
        c.command("automated GUI demo", [c.python, "-m", "superposition_lab", "--seed", "18", "--demo"], timeout=90)
        passports = c.files("particles/*.json")
        required = {"name", "seed", "amplitudes", "fingerprint", "stability", "fidelity", "c"}
        matching = False
        for path in passports:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                matching |= isinstance(data, dict) and data.get("seed") == 18 and required <= data.keys()
            except (ValueError, OSError):
                continue
        c.require("demo writes a seeded particle passport", matching)
    elif task == "straw-archer":
        for path in ("index.html", "styles.css", "README.md", "tests/run.mjs", "tools/check-syntax.js"):
            c.file(path)
        c.require("browser modules exist", c.files("src/*.js"))
        c.command("jsc game tests", [JSC, "-m", "tests/run.mjs"])
        c.command("jsc browser module syntax", [JSC, "tools/check-syntax.js"])
        c.http_server([c.python, "-m", "http.server", "{port}", "--bind", "127.0.0.1"],
                      {"": lambda body: "Straw Archer" in body and "importmap" in body})
    else:
        raise ValueError(task)
    return c.rows
