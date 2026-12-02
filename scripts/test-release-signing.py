#!/usr/bin/env python3
"""Model-free negative controls for the Release build's signing gate."""

import importlib.util
import os
from pathlib import Path
import plistlib
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "scripts/check-release-signing.py"
SPEC = importlib.util.spec_from_file_location("release_signing", CHECK)
SIGNING = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SIGNING)


class ReleaseSigningTests(unittest.TestCase):
    def setUp(self):
        self.settings = {
            "SRCROOT": str(ROOT), "CONFIGURATION": "Release",
            "CODE_SIGNING_ALLOWED": "YES", "CODE_SIGNING_REQUIRED": "YES",
            "ENABLE_HARDENED_RUNTIME": "YES", "CODE_SIGN_IDENTITY": "Apple Development",
            "DEVELOPMENT_TEAM": "TESTTEAM01",
            "CODE_SIGN_ENTITLEMENTS": "LLMini/LLMini.entitlements",
        }

    def adhoc(self):
        return dict(self.settings, CODE_SIGN_IDENTITY="-", DEVELOPMENT_TEAM="",
                    CODE_SIGN_ENTITLEMENTS="LLMini/LLMini-AdHoc.entitlements")

    def test_development_preserves_library_validation(self):
        self.assertIn("Apple Development", SIGNING.validate(self.settings))
        settings = dict(self.settings, CODE_SIGN_IDENTITY="0123456789ABCDEF",
                        EXPANDED_CODE_SIGN_IDENTITY_NAME="Apple Development: Fixture (TEST)")
        self.assertIn("Apple Development", SIGNING.validate(settings))

    def test_default_and_explicit_adhoc_have_required_entitlement(self):
        self.assertIn("ad-hoc", SIGNING.validate(self.adhoc()))
        self.assertIn("ad-hoc", SIGNING.validate(dict(self.adhoc(), LLMINI_ALLOW_ADHOC="YES")))

    def test_historical_command_cannot_bypass_gate(self):
        settings = dict(self.settings, CODE_SIGN_IDENTITY="-", DEVELOPMENT_TEAM="")
        for opt_in in ("NO", "YES"):
            settings["LLMINI_ALLOW_ADHOC"] = opt_in
            with self.subTest(opt_in=opt_in), self.assertRaisesRegex(ValueError, "disable-library-validation"):
                SIGNING.validate(settings)

    def test_unsigned_and_non_hardened_release_are_rejected(self):
        for key, value in (("CODE_SIGNING_ALLOWED", "NO"), ("CODE_SIGNING_ALLOWED", ""),
                           ("CODE_SIGNING_REQUIRED", "NO"), ("ENABLE_HARDENED_RUNTIME", "NO")):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                SIGNING.validate(dict(self.settings, **{key: value}))

    def test_invalid_certificate_modes_are_rejected(self):
        for overrides in ({"CODE_SIGN_IDENTITY": ""}, {"CODE_SIGN_IDENTITY": "Developer ID Application"},
                          {"DEVELOPMENT_TEAM": ""}, {"LLMINI_ALLOW_ADHOC": "YES"},
                          {"EXPANDED_CODE_SIGN_IDENTITY_NAME": "Sign to Run Locally"},
                          {"CODE_SIGN_ENTITLEMENTS": "LLMini/LLMini-AdHoc.entitlements"}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                SIGNING.validate(dict(self.settings, **overrides))

    def test_adhoc_requires_empty_team(self):
        with self.assertRaisesRegex(ValueError, "clear DEVELOPMENT_TEAM"):
            SIGNING.validate(dict(self.adhoc(), DEVELOPMENT_TEAM="TESTTEAM01"))

    def test_missing_or_invalid_entitlements_fail_closed(self):
        for path in ("", "LLMini/missing.entitlements"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                SIGNING.validate(dict(self.settings, CODE_SIGN_ENTITLEMENTS=path))
        fixtures = ROOT / ".local/fixtures"
        fixtures.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="release-signing-", dir=fixtures) as directory:
            path = Path(directory) / "fixture.entitlements"
            for data in (b"invalid", plistlib.dumps([]), plistlib.dumps({}),
                         plistlib.dumps({"com.apple.security.device.audio-input": False})):
                path.write_bytes(data)
                with self.subTest(data=data), self.assertRaises(ValueError):
                    SIGNING.validate(dict(self.settings, CODE_SIGN_ENTITLEMENTS=str(path)))

    def test_debug_test_host_remains_available_without_signing(self):
        self.assertEqual(SIGNING.validate({"CONFIGURATION": "Debug"}), "not a Release build")

    def test_real_script_exit_status_blocks_bad_command(self):
        environment = dict(os.environ, **self.settings, PYTHONDONTWRITEBYTECODE="1")
        environment.update(CODE_SIGN_IDENTITY="-", DEVELOPMENT_TEAM="", LLMINI_ALLOW_ADHOC="NO")
        result = subprocess.run([sys.executable, str(CHECK)], env=environment,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("disable-library-validation", result.stderr)


if __name__ == "__main__":
    unittest.main()
