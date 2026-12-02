"""Exercise the shipped metadata probe's content identity without importing MLX."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import textwrap
import unittest

ROOT = Path(__file__).resolve().parent.parent
source = (ROOT / 'LLMini/Services/ExternalMLXEngine.swift').read_text()
program = textwrap.dedent(source.split('static let describeProgram = """\n', 1)[1].split('\n        """', 1)[0])
function = next(n for n in ast.parse(program).body if isinstance(n, ast.FunctionDef) and n.name == 'runtime_content_fingerprint')
namespace = {'hashlib': hashlib, 'json': json, 'pathlib': __import__('pathlib')}
exec(compile(ast.Module(body=[function], type_ignores=[]), '<shipped fingerprint>', 'exec'), namespace)
fingerprint = namespace['runtime_content_fingerprint']


class Distribution:
    metadata = {'Name': 'fixture-runtime'}
    version = '1.0'

    def __init__(self, root):
        self.root = root
        self.files = ['fixture/model.py', 'fixture/runtime.so', 'fixture/shader.metallib',
                      'fixture/data.json', 'fixture-1.0.dist-info/RECORD', '../../../bin/fixture']

    def locate_file(self, relative):
        return self.root / relative


class FingerprintTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT / '.local/verification/2026-09-23/build241/runtime-content-tests'
        parent.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.python = self.root / 'python'
        self.python.write_bytes(b'interpreter')
        self.a = self.root / 'a'
        for relative in Distribution(self.a).files:
            if '..' in Path(relative).parts:
                continue
            file = self.a / relative
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(relative.encode())

    def hash(self, root):
        return fingerprint([Distribution(root)], self.python)

    def test_copy_and_alias_keep_content_identity(self):
        other = self.root / 'b'
        shutil.copytree(self.a, other)
        alias = self.root / 'alias'
        alias.symlink_to(self.a, target_is_directory=True)
        self.assertEqual(self.hash(self.a), self.hash(other))
        self.assertEqual(self.hash(self.a), self.hash(alias))

    def test_code_native_shader_resource_and_python_changes_invalidate(self):
        for relative in ['fixture/model.py', 'fixture/runtime.so', 'fixture/shader.metallib', 'fixture/data.json']:
            with self.subTest(relative=relative):
                before = self.hash(self.a)
                path = self.a / relative
                path.write_bytes(path.read_bytes() + b'changed')
                self.assertNotEqual(before, self.hash(self.a))
        before = self.hash(self.a)
        self.python.write_bytes(b'new interpreter')
        self.assertNotEqual(before, self.hash(self.a))

    def test_packaging_metadata_is_not_runtime_content(self):
        before = self.hash(self.a)
        (self.a / 'fixture-1.0.dist-info/RECORD').write_text('different installation')
        self.assertEqual(before, self.hash(self.a))
        # The separate existing environmentFingerprint still includes RECORD,
        # file paths, inode and timestamps for consent/revalidation.
        self.assertIn('file.name == "RECORD"', program)
        self.assertIn('stat.st_ino', program)


if __name__ == '__main__':
    unittest.main()
