#!/usr/bin/env python3
"""Run the isolated XCTest scheme and always export its skipped-capability report."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

from build_documentation import atomic_write_text
from test_coverage import export


def command(root, evidence, filters, release, source_packages=None):
    target = "LLMiniReleaseTests" if release else "LLMiniTests"
    classes = set(re.findall(r"\bclass\s+(\w+Tests)\b", "\n".join(p.read_text() for p in (root / target).glob("*.swift"))))
    if any(f.split("/")[0] not in classes for f in filters):
        raise ValueError("Unknown XCTest class in selection")
    cmd = ["xcodebuild", "test", "-project", "LLMini.xcodeproj", "-scheme",
           "LLMiniReleaseAcceptance" if release else "LLMini", "-derivedDataPath", ".local/builds/DerivedData",
           "-destination", "platform=macOS,arch=arm64", "-skipPackagePluginValidation", "-skipMacroValidation",
           "-parallel-testing-enabled", "NO", "-resultBundlePath", str(evidence / "tests.xcresult")]
    cmd += ["-disableAutomaticPackageResolution", "-onlyUsePackageVersionsFromResolvedFile", "-skipPackageUpdates"]
    if source_packages is not None:
        cmd += ["-clonedSourcePackagesDirPath", str(source_packages)]
    if release:
        cmd += ["-configuration", "OptimizedTests", "ENABLE_TESTABILITY=YES", "ARCHS=arm64", "ONLY_ACTIVE_ARCH=YES",
                "CODE_SIGN_INJECT_BASE_ENTITLEMENTS=YES"]
    return cmd + ["-only-testing:" + target + "/" + f for f in filters]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True, help="New directory inside repository .local/verification")
    parser.add_argument("--only", action="append", default=[], metavar="CLASS[/METHOD]")
    parser.add_argument("--release-acceptance", action="store_true", help="Optimized XCTest host, not the distributable release")
    parser.add_argument("--source-packages", type=Path, help="Reuse a pinned shared SourcePackages checkout")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    evidence = args.evidence.resolve()
    if not evidence.is_relative_to(root / ".local/verification"):
        parser.error("Evidence must be inside repository .local/verification")
    cmd = command(root, evidence, args.only, args.release_acceptance, args.source_packages)
    evidence.mkdir(parents=True, exist_ok=False)
    def write(name, text):
        atomic_write_text(evidence / name, text, expected_original=None)
    write("command.json", json.dumps(cmd, indent=2) + "\n")
    write("source-revision.txt", subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True))
    # Preserve the actual pre-run diff, including a clean tree, as raw evidence.
    (evidence / "source.diff").write_bytes(subprocess.check_output(["git", "diff", "HEAD"], cwd=root))
    started = time.monotonic()
    with (evidence / "xcodebuild.log").open("xb") as log:
        code = subprocess.call(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT)
    write("run.json", json.dumps({"exitCode": code, "seconds": time.monotonic() - started,
                                  "selection": args.only, "releaseAcceptance": args.release_acceptance}, indent=2) + "\n")
    result = evidence / "tests.xcresult"
    if result.exists():
        report = export(result, evidence)
        print(json.dumps({k: v for k, v in report.items() if k != "capabilities"}), flush=True)
        if report["passed"] + report["failed"] + report["skipped"] == 0:
            raise RuntimeError("XCTest ran no tests")
    elif code == 0:
        raise RuntimeError("XCTest returned success without a result bundle")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
