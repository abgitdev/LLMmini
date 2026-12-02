#!/usr/bin/env python3
"""Read-only owner-store guard for development test and acceptance processes."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import plistlib
import pwd
import sqlite3
import subprocess


OWNER_BUNDLE_ID = "io.github.abgitdev.llmmini"
DEVELOPMENT_BUNDLE_ID = OWNER_BUNDLE_ID + ".dev"


def owner_home():
    # HOME and CFFIXED_USER_HOME belong to the child and are not owner identity.
    return Path(pwd.getpwuid(os.getuid()).pw_dir)


def owner_store_path():
    return owner_home() / "Library/Application Support" / OWNER_BUNDLE_ID / "Chats.store"


def owner_store_counts(path=None):
    path = Path(path) if path is not None else owner_store_path()
    if not path.is_file():
        raise RuntimeError(f"Owner store guard cannot read existing store: {path}")
    # mode=ro forbids creation and writes; use a single read transaction so both
    # row counts describe one SQLite snapshot, including the existing WAL.
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5) as database:
        database.execute("PRAGMA query_only=ON")
        database.execute("BEGIN")
        return {"threads": database.execute("SELECT count(*) FROM ZCHATTHREAD").fetchone()[0],
                "messages": database.execute("SELECT count(*) FROM ZSTOREDMESSAGE").fetchone()[0]}


@contextmanager
def protect_owner_store(receipt=None, path=None):
    path = Path(path) if path is not None else owner_store_path()
    initially_absent = not path.exists() and not path.is_symlink()
    before = {"exists": False} if initially_absent else owner_store_counts(path)
    record = {"before": before}
    try:
        yield record
    finally:
        try:
            if initially_absent:
                if path.exists() or path.is_symlink():
                    raise RuntimeError("A previously absent production store was created")
                after = {"exists": False}
            else:
                after = owner_store_counts(path)
            record.update(after=after, unchanged=before == after, nondecreasing=all(after[key] >= before[key] for key in before))
        except Exception as error:
            record.update(unchanged=False, afterError=str(error))
            raise RuntimeError("STOP: owner store could not be checked after the process") from error
        finally:
            if receipt is not None:
                Path(receipt).write_text(json.dumps(record, indent=2) + "\n")
        if any(after[key] < before[key] for key in before):
            raise RuntimeError(f"STOP: owner chat store changed: {before} -> {after}")


def require_development_bundle(app, expected=DEVELOPMENT_BUNDLE_ID):
    info = plistlib.loads((Path(app) / "Contents/Info.plist").read_bytes())
    actual = info.get("CFBundleIdentifier")
    if not expected or expected == OWNER_BUNDLE_ID or actual != expected:
        raise RuntimeError(f"Refusing application identity {actual!r}; expected distinct {expected!r}")
    return actual


def require_development_test_command(command, expected=DEVELOPMENT_BUNDLE_ID):
    if any(Path(part).name == "xcodebuild" for part in command):
        identifiers = [part.split("=", 1)[1] for part in command
                       if part.startswith("PRODUCT_BUNDLE_IDENTIFIER=")]
        if expected == OWNER_BUNDLE_ID or identifiers != [expected]:
            raise RuntimeError("xcodebuild requires exactly one distinct PRODUCT_BUNDLE_IDENTIFIER=" + expected)
        # A prebuilt test manifest can carry a different host identity even when
        # xcodebuild receives a build setting. Inspect every referenced host.
        if "test-without-building" in command:
            raise RuntimeError("Use a guarded test build; unchecked prebuilt test hosts are not permitted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--app", type=Path, help="Check the exact app bundle before launching it")
    parser.add_argument("--bundle-id", default=DEVELOPMENT_BUNDLE_ID)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("A command after -- is required")
    require_development_test_command(command, args.bundle_id)
    if args.app is not None:
        require_development_bundle(args.app, args.bundle_id)
    with protect_owner_store(args.receipt) as record:
        print(json.dumps({"ownerStoreBefore": record["before"]}), flush=True)
        result = subprocess.run(command, check=False)
    print(json.dumps({"ownerStoreAfter": record["after"], "unchanged": record["unchanged"]}), flush=True)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
