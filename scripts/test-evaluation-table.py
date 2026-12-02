#!/usr/bin/env python3
"""Deterministic checks for the evaluation table and publication scanner."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
import sys
import subprocess
import shutil
sys.dont_write_bytecode = True


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


table = module('evaluation_table', 'evaluation-table.py')
privacy = module('publication_inventory', 'publication-inventory.py')


class EvaluationTableTests(unittest.TestCase):
    def test_comparable_runs_and_different_source_remain_separate(self):
        output = Path(__file__).resolve().parent.parent / '.local/fixtures'
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output, prefix='evaluation-table-') as root:
            root = Path(root)
            base = dict(schemaVersion=1, model='fixture', packageFingerprint='a'*64,
                        sourceRevision='c'*40, sourceFingerprint='b'*64, task='counter',
                        durationSeconds=4, toolCalls=3, failedToolCalls=0, failureReason=None)
            for index in range(3):
                record = dict(base, runID=str(index), passed=index != 1)
                if index == 1: record['failureReason'] = 'wrong measured value'
                if index == 2: record['sourceFingerprint'] = 'd'*64
                (root / f'{index}-evaluation.json').write_text(json.dumps(record))
            rows = table.summarize(root)
            self.assertEqual([r['runs'] for r in rows], [2, 1])
            self.assertEqual([r['passed'] for r in rows], [1, 1])
            self.assertEqual(rows[0]['failures'], ['wrong measured value'])
            (root / 'duplicate-evaluation.json').write_text((root / '0-evaluation.json').read_text())
            with self.assertRaises(ValueError): table.summarize(root)

    def test_scanner_detects_private_paths_and_does_not_need_their_values_in_report(self):
        self.assertIsNotNone(privacy.PATTERNS['home-path'].search('/Users/some-private-name/project'))
        self.assertIsNotNone(privacy.PATTERNS['volume-name'].search('/Volumes/Private disk/project'))
        self.assertIsNone(privacy.PATTERNS['home-path'].search('/Users/example/project'))

    def test_public_check_blocks_new_leaks_and_changes_to_reviewed_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scripts = root / 'scripts'
            scripts.mkdir()
            for name in ('publication-inventory.py', 'publication-inventory-policy.json',
                         'publication-artifact-provenance.json'):
                shutil.copy(Path(__file__).with_name(name), scripts / name)
            subprocess.run(['git', 'init', '-q', str(root)], check=True)
            def check():
                subprocess.run(['git', '-C', str(root), 'add', '.'], check=True)
                return subprocess.run([sys.executable, str(scripts / 'publication-inventory.py'),
                                       '--check-public'], capture_output=True, text=True).returncode
            self.assertEqual(check(), 0)
            candidate = root / 'new.txt'
            for leak in ('person@private-company.test', '/Users/private-person/project',
                         '-----BEGIN RSA PRIVATE KEY-----'):
                candidate.write_text(leak + '\n')
                self.assertEqual(check(), 1, leak)
            candidate.unlink()
            subprocess.run(['git', '-C', str(root), 'rm', '--cached', '-q', 'new.txt'], check=True)
            reviewed = root / 'LLMiniTests/WorkspaceSkillRuntimeTests.swift'
            reviewed.parent.mkdir()
            reviewed.write_bytes((Path(__file__).resolve().parent.parent /
                                  'LLMiniTests/WorkspaceSkillRuntimeTests.swift').read_bytes())
            self.assertEqual(check(), 0)
            with reviewed.open('a') as stream:
                stream.write('\n-----BEGIN RSA PRIVATE KEY-----\n')
            self.assertEqual(check(), 1)
            reviewed.unlink()
            subprocess.run(['git', '-C', str(root), 'rm', '--cached', '-q', str(reviewed.relative_to(root))], check=True)
            artifact = root / 'LLMiniTests/Fixtures/Build276Chats.store'
            artifact.parent.mkdir()
            artifact.write_bytes((Path(__file__).resolve().parent.parent /
                                  'LLMiniTests/Fixtures/Build276Chats.store').read_bytes())
            self.assertEqual(check(), 0)
            with artifact.open('ab') as stream:
                stream.write(b'changed')
            self.assertEqual(check(), 1)


if __name__ == '__main__': unittest.main()
