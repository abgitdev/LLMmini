#!/usr/bin/env python3
"""Guard and instrumentation checks; no physical model is loaded."""
import ast
import json
from pathlib import Path
import unittest
import uuid
from k2_memory_probe import Settings, source_worker, stop_reason, thrashing_detected, write, worker_sandbox_profile


class Probe(unittest.TestCase):
    def test_sandbox_uses_selected_models_and_current_account_paths(self):
        profile = worker_sandbox_profile(Path('/Users/example'), Path('/fixture/Models with "quotes"'))
        self.assertIn('(deny file-read* file-write* (subpath "/Users/example/Library/Preferences"))', profile)
        self.assertIn('(deny file-write* (subpath "/Users/example/Library"))', profile)
        self.assertIn('(deny file-write* (subpath "/fixture/Models with \\"quotes\\""))', profile)
        self.assertIn('(deny network*)', profile)

    def test_critical_pressure_and_three_samples_are_explicit(self):
        settings = Settings()
        self.assertEqual(stop_reason(settings, {'pressure': 4}, 0), 'critical_pressure')
        for count in [0, 1, 2]: self.assertIsNone(stop_reason(settings, {'pressure': 2}, count))
        self.assertEqual(stop_reason(settings, {'pressure': 1}, 3), 'available_below_reserve')

    def test_swap_growth_never_stops_the_worker(self):
        self.assertIsNone(stop_reason(Settings(), {'pressure': 1, 'swapUsedBytes': 20 * 1024**3}, 0))

    def test_slow_decode_alone_does_not_prove_memory_thrashing(self):
        settings = Settings()
        self.assertFalse(thrashing_detected(settings, 0, 0, 0.2))
        self.assertFalse(thrashing_detected(settings, 0, 3 * 1024**3, 0.2))
        self.assertFalse(thrashing_detected(settings, 90, 0, 5))
        self.assertTrue(thrashing_detected(settings, 90, 3 * 1024**3, 5))
        self.assertTrue(thrashing_detected(settings, 90, 0, 0.2))

    def test_settings_do_not_depend_on_any_output_name(self):
        source = Path(__file__).with_name('k2_memory_probe.py').read_text()
        self.assertNotIn('OUT.name', source)
        self.assertNotIn('out.name', source)
        self.assertGreaterEqual(Settings().generation_seconds, 1800)

    def test_context_checkpoints_are_ordered_and_saved_before_larger_context(self):
        settings = Settings()
        self.assertEqual(settings.context_tokens, 32768)
        self.assertEqual(settings.checkpoint_context_tokens, [8192, 32768])
        source = Path(__file__).with_name('k2_memory_probe.py').read_text()
        self.assertIn("write(out, f'completed-context-{declared_context}.json', point)", source)
        self.assertIn("s['elapsed'] <= point['elapsed']", source)
        self.assertIn("'largestCompletedContext'", source)
        self.assertIn('no 8k-to-32k extrapolation', source)

    def test_source_instrumentation_adds_only_reply_counters_and_prefill_observation(self):
        original, instrumented = source_worker(Path(__file__).resolve().parents[1])
        before, after = ast.parse(original), ast.parse(instrumented)
        definitions_before = {n.name: ast.dump(n) for n in before.body if isinstance(n, ast.FunctionDef)}
        definitions_after = {n.name: ast.dump(n) for n in after.body if isinstance(n, ast.FunctionDef)}
        changed = {name for name in definitions_before if definitions_before[name] != definitions_after[name]}
        self.assertEqual(changed, {'reply', 'generate_pass'})
        self.assertIn("event='probe_prefill_complete'", instrumented)
        self.assertNotIn('# CODEC_REGISTRY', instrumented)

    def test_evidence_writer_cannot_overwrite_a_previous_run(self):
        path = Path(__file__).resolve().parents[1] / '.local/verification/2026-09-23/build241/probe-unit-fixtures' / str(uuid.uuid4())
        path.mkdir(parents=True)
        write(path, 'preflight.json', {'availableBytes': 123})
        with self.assertRaises(FileExistsError): write(path, 'preflight.json', {'availableBytes': 999})
        self.assertEqual(json.loads((path / 'preflight.json').read_text()), {'availableBytes': 123})


if __name__ == '__main__': unittest.main(verbosity=2)
