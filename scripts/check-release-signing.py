#!/usr/bin/env python3
"""Reject unusable Release signing settings before compiling the application."""

import os
from pathlib import Path
import plistlib
import sys


def validate(environment):
    if environment.get("CONFIGURATION") != "Release":
        return "not a Release build"
    if environment.get("CODE_SIGNING_ALLOWED") != "YES":
        raise ValueError("Release requires code signing; CODE_SIGNING_ALLOWED must be YES")
    if environment.get("CODE_SIGNING_REQUIRED") == "NO":
        raise ValueError("Release must not disable CODE_SIGNING_REQUIRED")
    if environment.get("ENABLE_HARDENED_RUNTIME") != "YES":
        raise ValueError("Release requires ENABLE_HARDENED_RUNTIME=YES")

    entitlement_path = environment.get("CODE_SIGN_ENTITLEMENTS", "")
    if not entitlement_path:
        raise ValueError("Release requires explicit application entitlements")
    path = Path(entitlement_path)
    if not path.is_absolute():
        path = Path(environment.get("SRCROOT", ".")) / path
    try:
        entitlements = plistlib.loads(path.read_bytes())
    except (OSError, plistlib.InvalidFileException, ValueError) as error:
        raise ValueError("cannot read Release entitlements: " + str(path)) from error
    if not isinstance(entitlements, dict):
        raise ValueError("Release entitlements must be a property-list dictionary")
    if entitlements.get("com.apple.security.device.audio-input") is not True:
        raise ValueError("Release must preserve the microphone entitlement")

    identity = environment.get("CODE_SIGN_IDENTITY", "").strip()
    expanded_name = environment.get("EXPANDED_CODE_SIGN_IDENTITY_NAME", "").strip()
    team = environment.get("DEVELOPMENT_TEAM", "").strip()
    opt_in = environment.get("LLMINI_ALLOW_ADHOC") == "YES"
    disables_validation = entitlements.get("com.apple.security.cs.disable-library-validation") is True
    if identity == "-":
        if team:
            raise ValueError("ad-hoc Release must clear DEVELOPMENT_TEAM")
        if not disables_validation:
            raise ValueError("ad-hoc hardened Release requires com.apple.security.cs.disable-library-validation=true")
        return "ad-hoc with library-validation entitlement"

    if opt_in:
        raise ValueError("LLMINI_ALLOW_ADHOC=YES requires CODE_SIGN_IDENTITY=-")
    effective_identity = expanded_name or identity
    if not effective_identity.startswith("Apple Development") or not team:
        raise ValueError("Release requires Apple Development and a nonempty DEVELOPMENT_TEAM; signing failure never falls back to ad-hoc")
    if disables_validation:
        raise ValueError("Apple Development Release must retain library validation")
    return "Apple Development with library validation"


def main():
    try:
        mode = validate(os.environ)
    except ValueError as error:
        print("Release signing guard: " + str(error), file=sys.stderr)
        return 1
    print("Release signing guard: " + mode)
    return 0


if __name__ == "__main__":
    sys.exit(main())
