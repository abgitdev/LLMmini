#!/usr/bin/env python3
"""Exercise notices table provenance checks against stale inventory rows."""

import importlib.util
from pathlib import Path
import re
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("third_party_notices", ROOT / "scripts/check-third-party-notices.py")
NOTICES = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(NOTICES)
DOCUMENT = ROOT / "THIRD_PARTY_NOTICES.md"


class InventoryProvenanceTests(unittest.TestCase):
    def test_checked_in_inventory_matches_source_provenance(self):
        self.assertEqual(NOTICES.audit(ROOT)["errors"], [])

    def test_revision_must_match_its_row_even_if_the_right_value_appears_elsewhere(self):
        for component in (
            "Embedded llama.cpp / ggml",
            "MLX Swift",
            "MLXLMCommon, MLXLLM, MLXVLM and MLXEmbedders",
            "OpenComputerUseKit",
            "SwiftTerm",
            "MLX C++ core",
            "MLX C bindings",
        ):
            with self.subTest(component=component):
                self.assert_stale_row(component, r"[0-9a-f]{40}", "0" * 40)

    def test_llama_tag_must_match_bootstrap(self):
        self.assert_stale_row("Embedded llama.cpp / ggml", r"[^;]+", "stale-build")

    def assert_stale_row(self, component, pattern, stale):
        with tempfile.TemporaryDirectory(prefix="notices-") as directory:
            repository = Path(directory)
            for name in ("Packages", "LLMini", "LLMini.xcodeproj", "scripts"):
                (repository / name).symlink_to(ROOT / name, target_is_directory=True)
            document = DOCUMENT.read_bytes().decode()
            prefix = f"| {component} | "
            row, = (line for line in document.splitlines() if line.startswith(prefix))
            version, source = row.removeprefix(prefix).split(" | ", 1)
            replacement, count = re.subn(pattern, stale, version)
            self.assertGreater(count, 0)
            altered = document.replace(row, prefix + replacement + " | " + source, 1)
            (repository / DOCUMENT.name).write_bytes((altered + f"\n{version}\n").encode())
            self.assertIn(f"Stale dependency inventory row: {component}", NOTICES.audit(repository)["errors"])


if __name__ == "__main__":
    unittest.main()
