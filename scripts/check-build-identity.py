#!/usr/bin/env python3
"""Keep development applications and every hosted XCTest off the shipping identity."""

import os
from pathlib import Path
import plistlib
import sys

PRODUCTION = "io.github.abgitdev.llmmini"


def development_identifier(identifier):
    return isinstance(identifier, str) and identifier.startswith(PRODUCTION + ".dev")


def validate(environment, *, test_host=False):
    if not test_host:
        identifier = environment.get("PRODUCT_BUNDLE_IDENTIFIER")
        conditions = environment.get("SWIFT_ACTIVE_COMPILATION_CONDITIONS", "") + " " + environment.get("OTHER_SWIFT_FLAGS", "")
        nonshipping = environment.get("CONFIGURATION") != "Release" or "LLMINI_RELEASE_ACCEPTANCE" in conditions
        if nonshipping and not development_identifier(identifier):
            raise ValueError("Non-shipping application builds require a development bundle identifier")
        return identifier

    # Inspect the built dependency itself, rather than trusting test-target
    # settings or an environment variable that the host does not consume.
    host = Path(environment.get("TEST_HOST", ""))
    if host.name != "LLMmini" or host.parent.name != "MacOS" or host.parent.parent.name != "Contents":
        raise ValueError("Unexpected XCTest host executable")
    info = plistlib.loads((host.parent.parent / "Info.plist").read_bytes())
    identifier = info.get("CFBundleIdentifier")
    if not development_identifier(identifier):
        raise ValueError("XCTest must use a development host; select Debug or OptimizedTests")
    return identifier


def main():
    try:
        identifier = validate(os.environ, test_host="--test-host" in sys.argv[1:])
    except (ValueError, OSError, plistlib.InvalidFileException) as error:
        print("Bundle identity guard: " + str(error), file=sys.stderr)
        return 1
    print("Bundle identity guard: " + str(identifier))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
