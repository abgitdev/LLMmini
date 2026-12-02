#!/usr/bin/env python3
"""Installer image regressions on a tiny ad-hoc signed fake app; needs hdiutil, not the real app."""
import contextlib
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location("make_dmg", Path(__file__).with_name("make-dmg.py"))
DMG = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DMG)


def fake_app(folder, version="1.0.0", build="1", identifier=DMG.BUNDLE_IDENTIFIER, sign=True):
    app = folder / "LLMmini.app"
    (app / "Contents/MacOS").mkdir(parents=True)
    (app / "Contents/Info.plist").write_bytes(plistlib.dumps({
        "CFBundleIdentifier": identifier, "CFBundleExecutable": "LLMmini", "CFBundleName": "LLMmini",
        "CFBundlePackageType": "APPL", "CFBundleShortVersionString": version, "CFBundleVersion": build}))
    shutil.copy("/usr/bin/true", app / "Contents/MacOS/LLMmini")
    if sign:
        subprocess.run(["codesign", "--force", "--sign", "-", "--timestamp=none", str(app)],
                       check=True, capture_output=True)
    return app


class MakeDMGTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="make-dmg-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(os.path.realpath(temporary.name))
        self.output = self.root / "output"
        self.work = self.root / "work"
        self.output.mkdir()
        self.work.mkdir()

    def make(self, app):
        return DMG.make_dmg(app, self.output, work_root=self.work)

    def assertNothingLeft(self, expected=()):
        self.assertEqual(sorted(p.name for p in self.output.iterdir()), sorted(expected))
        self.assertEqual(list(self.work.iterdir()), [], "staging folder left behind")
        listing = plistlib.loads(subprocess.run(["hdiutil", "info", "-plist"], capture_output=True,
                                                check=True).stdout)
        mounted = [image.get("image-path", "") for image in listing.get("images", [])]
        self.assertEqual([path for path in mounted if path.startswith(str(self.root))], [],
                         "image left attached")

    def test_image_holds_the_signed_app_and_an_applications_link(self):
        app = fake_app(self.root, version="2.3.4", build="17")
        receipt = self.make(app)
        image = self.output / "LLMmini-2.3.4.dmg"
        self.assertEqual(receipt["dmg"], str(image))
        self.assertEqual((receipt["version"], receipt["build"]), ("2.3.4", "17"))
        self.assertEqual(receipt["bytes"], image.stat().st_size)
        self.assertEqual(receipt["sha256"], hashlib.sha256(image.read_bytes()).hexdigest())
        self.assertNothingLeft(["LLMmini-2.3.4.dmg"])
        info = plistlib.loads(subprocess.run(["hdiutil", "imageinfo", "-plist", str(image)],
                                             capture_output=True, check=True).stdout)
        self.assertEqual(info["Format"], "UDZO")
        mount = self.root / "check"
        mount.mkdir()
        subprocess.run(["hdiutil", "attach", "-readonly", "-nobrowse", "-noautoopen", "-mountpoint",
                        str(mount), "-quiet", str(image)], check=True)
        try:
            names = sorted(p.name for p in mount.iterdir() if not p.name.startswith("."))
            self.assertEqual(names, ["Applications", "LLMmini.app"])
            self.assertEqual(os.readlink(mount / "Applications"), "/Applications")
            subprocess.run(["codesign", "--verify", "--deep", "--strict", str(mount / "LLMmini.app")], check=True)
        finally:
            DMG.detach(image)
        self.assertNothingLeft(["LLMmini-2.3.4.dmg"])

    def test_refuses_an_app_whose_signature_does_not_verify(self):
        for case in ("unsigned", "changed after signing"):
            with self.subTest(case=case):
                folder = self.root / case.replace(" ", "-")
                folder.mkdir()
                app = fake_app(folder, sign=case != "unsigned")
                if case != "unsigned":
                    with (app / "Contents/MacOS/LLMmini").open("ab") as stream:
                        stream.write(b"\0")
                with self.assertRaisesRegex(RuntimeError, "does not verify"):
                    self.make(app)
                self.assertNothingLeft()

    def test_refuses_another_bundle_or_an_unusable_version(self):
        cases = ({"identifier": DMG.BUNDLE_IDENTIFIER + ".dev"}, {"version": "1.0 beta"},
                 {"version": "1.0.0/../x"}, {"build": "1a"})
        for index, changes in enumerate(cases):
            with self.subTest(changes=changes):
                folder = self.root / str(index)
                folder.mkdir()
                with self.assertRaises(RuntimeError):
                    self.make(fake_app(folder, sign=False, **changes))
                self.assertNothingLeft()

    def test_never_replaces_an_existing_image(self):
        (self.output / "LLMmini-1.0.0.dmg").write_bytes(b"earlier image")
        with self.assertRaisesRegex(RuntimeError, "Refusing to replace"):
            self.make(fake_app(self.root))
        self.assertEqual((self.output / "LLMmini-1.0.0.dmg").read_bytes(), b"earlier image")
        self.assertNothingLeft(["LLMmini-1.0.0.dmg"])

    def test_an_image_that_appears_during_the_checks_is_kept(self):
        def appear(image, work, version, build):
            (self.output / "LLMmini-1.0.0.dmg").write_bytes(b"image made meanwhile")
        with patch.object(DMG, "check_image", side_effect=appear):
            with self.assertRaisesRegex(RuntimeError, "Refusing to replace"):
                self.make(fake_app(self.root))
        self.assertEqual((self.output / "LLMmini-1.0.0.dmg").read_bytes(), b"image made meanwhile")
        self.assertNothingLeft(["LLMmini-1.0.0.dmg"])

    def test_a_failure_inside_the_mounted_image_detaches_and_removes_everything(self):
        def fail(volume, version, build):
            self.assertTrue((volume / "LLMmini.app").is_dir())
            raise RuntimeError("check failed")
        with patch.object(DMG, "check_mounted", side_effect=fail) as check:
            with self.assertRaisesRegex(RuntimeError, "check failed"):
                self.make(fake_app(self.root))
        check.assert_called_once()
        self.assertNothingLeft()

    def test_an_image_over_the_updater_asset_limit_is_refused(self):
        with patch.object(DMG, "MAXIMUM_BYTES", 1024):
            with self.assertRaisesRegex(RuntimeError, "updater refuses"):
                self.make(fake_app(self.root))
        self.assertNothingLeft()

    def test_signs_and_notarizes_nothing(self):
        calls = []
        original = subprocess.run
        def record(arguments, *rest, **kwargs):
            calls.append(list(arguments))
            return original(arguments, *rest, **kwargs)
        app = fake_app(self.root)
        with patch.object(DMG.subprocess, "run", side_effect=record):
            self.make(app)
        self.assertTrue(calls)
        for arguments in calls:
            self.assertFalse({"--sign", "-s", "notarytool", "stapler", "--force"} & set(arguments), arguments)
            self.assertNotIn(Path(arguments[0]).name, ("xcrun", "spctl", "xattr"), arguments)
        self.assertIn(["codesign", "--verify", "--deep", "--strict", str(app)], calls)
        self.assertNothingLeft(["LLMmini-1.0.0.dmg"])

    def test_command_line_prints_the_checksum_and_reports_errors(self):
        app = fake_app(self.root)
        out = io.StringIO()
        with patch("sys.argv", ["make-dmg.py", str(app), "--output-dir", str(self.output)]), \
             patch.object(DMG.tempfile, "tempdir", str(self.work)), contextlib.redirect_stdout(out):
            DMG.main()
        digest = hashlib.sha256((self.output / "LLMmini-1.0.0.dmg").read_bytes()).hexdigest()
        self.assertIn(f"SHA-256  {digest}  LLMmini-1.0.0.dmg", out.getvalue())
        error = io.StringIO()
        with patch("sys.argv", ["make-dmg.py", str(app), "--output-dir", str(self.output)]), \
             contextlib.redirect_stderr(error), self.assertRaises(SystemExit) as exit:
            DMG.main()
        self.assertEqual(exit.exception.code, 1)
        self.assertIn("Refusing to replace", error.getvalue())
        self.assertNothingLeft(["LLMmini-1.0.0.dmg"])


if __name__ == "__main__":
    unittest.main()
