#!/usr/bin/env python3
"""Model-free privacy regression for the shipped llama framework, including Metal text."""
from pathlib import Path
import unittest


class LlamaFrameworkPrivacyTests(unittest.TestCase):
    def test_framework_contains_no_absolute_host_paths(self):
        framework = Path(__file__).resolve().parent.parent / "Vendor/llama.framework/Versions/A"
        self.assertTrue((framework / "llama").is_file(), "Missing framework binary")
        for path in sorted(framework.rglob("*")):
            if path.is_file():
                with self.subTest(file=str(path.relative_to(framework))):
                    data = path.read_bytes()
                    # Read raw bytes too: strings(1) can miss short or NUL-delimited paths.
                    for prefix in (b"/Users/", b"/Volumes/"):
                        self.assertFalse(prefix in data, "Absolute host path in framework")


if __name__ == "__main__":
    unittest.main()
