#!/usr/bin/env python3
"""Check current reports, optionally against Git, as the last session action."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess

from build_documentation import validate_report


def inspect(path, minimum_lines, *, root=None, reference=None):
    if path.is_symlink():
        raise ValueError(f"Build report is a symlink: {path}")
    data = path.read_bytes()
    validate_report(data, path, minimum_lines)
    if reference is not None:
        relative = path.resolve().relative_to(root).as_posix()
        expected = subprocess.check_output(["git", "-C", str(root), "show", f"{reference}:{relative}"])
        if data != expected:
            raise ValueError(f"Build report differs from {reference}: {path}")
    return {"path": str(path), "bytes": len(data), "lines": len(data.decode("utf-8").splitlines()),
            "sha256": hashlib.sha256(data).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--minimum-lines", type=int, default=20)
    parser.add_argument("--reference", help="Require current bytes to equal this Git commit")
    parser.add_argument("--final", action="store_true",
                        help="Finish with fresh report reads and actual Git status; defaults to HEAD comparison")
    arguments = parser.parse_args()
    root = None
    reference = None
    if arguments.reference or arguments.final:
        root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()).resolve()
        reference = subprocess.check_output(
            ["git", "rev-parse", "--verify", (arguments.reference or "HEAD") + "^{commit}"], text=True).strip()
    if arguments.final:
        subprocess.run(["git", "diff", "--check"], check=True)
        subprocess.run(["git", "diff", "--cached", "--check"], check=True)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    reports = [inspect(path, arguments.minimum_lines, root=root, reference=reference)
               for path in arguments.reports]
    result = reports
    if arguments.final:
        status = subprocess.check_output(["git", "status", "--porcelain=v1", "--untracked-files=all"], text=True)
        result = {"verifiedUTC": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  "repository": str(root), "head": head,
                  "reference": reference, "reports": reports, "cleanTree": not status,
                  "gitStatus": status}
    print(json.dumps(result, indent=2))
