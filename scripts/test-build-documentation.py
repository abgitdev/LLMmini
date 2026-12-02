#!/usr/bin/env python3
"""Model-free regression checks for documentation loss and final session checks."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from build_documentation import atomic_write_text


CHECK = Path(__file__).with_name("check-build-documentation.py").resolve()
REPORT = "# Report\n\n## Scope\n\n" + "Retained release evidence.\n" * 25 + "\n## Acceptance\n\nVerified.\n"


class DocumentationTests(unittest.TestCase):
    def setUp(self):
        fixtures = Path(__file__).resolve().parents[1] / ".local/fixtures"
        fixtures.mkdir(parents=True, exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(prefix="documentation-", dir=fixtures)
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.report = self.root / "BUILD220_GOAL_MODE.md"
        self.report.write_text(REPORT)
        self.original = self.report.read_bytes()

    def git(self, *arguments):
        return subprocess.check_output(["git", "-C", str(self.root), *arguments], stderr=subprocess.STDOUT)

    def checkpoint(self):
        return subprocess.run(["python3", str(CHECK), "--final", str(self.report)],
                              cwd=self.root, capture_output=True, text=True)

    def prepare_git(self):
        self.git("init", "-q")
        self.git("add", self.report.name)
        self.git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "Baseline")

    def test_empty_and_header_only_output_preserve_original(self):
        for text in ["", "# ", "# Report\n"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                atomic_write_text(self.report, text, expected_original=self.original)
            self.assertEqual(self.report.read_bytes(), self.original)

    def test_failed_flush_or_replace_preserves_original(self):
        for operation in ["os.fsync", "os.replace"]:
            with self.subTest(operation=operation), patch("build_documentation." + operation, side_effect=OSError("fixture failure")):
                with self.assertRaises(OSError):
                    atomic_write_text(self.report, REPORT + "Updated.\n", expected_original=self.original)
            self.assertEqual(self.report.read_bytes(), self.original)
            self.assertEqual(list(self.root.glob(".*.tmp")), [])

    def test_stale_input_and_concurrent_edit_are_preserved(self):
        changed = b"Owner edit\n"
        self.report.write_bytes(changed)
        with self.assertRaises(ValueError):
            atomic_write_text(self.report, REPORT, expected_original=self.original)
        self.assertEqual(self.report.read_bytes(), changed)
        self.report.write_bytes(self.original)
        with patch("build_documentation.os.fsync", side_effect=lambda _: self.report.write_bytes(changed)):
            with self.assertRaises(ValueError):
                atomic_write_text(self.report, REPORT, expected_original=self.original)
        self.assertEqual(self.report.read_bytes(), changed)

    def test_unique_temporary_file_preserves_stale_temporary_and_mode(self):
        stale = self.report.with_name(self.report.name + ".build220-tmp")
        stale.write_bytes(b"Previous interrupted run\n")
        self.report.chmod(0o640)
        inode = self.report.stat().st_ino
        atomic_write_text(self.report, REPORT + "Updated.\n", expected_original=self.original)
        self.assertNotEqual(self.report.stat().st_ino, inode)
        self.assertEqual(self.report.stat().st_mode & 0o777, 0o640)
        self.assertEqual(stale.read_bytes(), b"Previous interrupted run\n")
        self.assertEqual(self.report.read_text(), REPORT + "Updated.\n")

    def test_symlink_destination_is_rejected(self):
        destination = self.root / "owner.md"
        self.report.rename(destination)
        self.report.symlink_to(destination)
        with self.assertRaises(ValueError):
            atomic_write_text(self.report, REPORT, expected_original=self.original)
        self.assertEqual(destination.read_bytes(), self.original)

    def test_final_check_catches_late_truncation_and_full_length_rewrite(self):
        self.prepare_git()
        accepted = self.checkpoint()
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        self.assertTrue(json.loads(accepted.stdout)["cleanTree"])
        for text in ["", "# ", REPORT.replace("Verified", "Rejected")]:
            self.report.write_text(text)
            rejected = self.checkpoint()
            self.assertNotEqual(rejected.returncode, 0)
            self.assertEqual(self.report.read_text(), text)

    def test_final_check_reports_actual_dirty_tree(self):
        self.prepare_git()
        (self.root / "pending.md").write_text("Pending documentation edit\n")
        result = self.checkpoint()
        self.assertEqual(result.returncode, 0, result.stderr)
        receipt = json.loads(result.stdout)
        self.assertFalse(receipt["cleanTree"])
        self.assertIn("?? pending.md", receipt["gitStatus"])


if __name__ == "__main__":
    unittest.main()
