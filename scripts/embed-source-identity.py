#!/usr/bin/env python3
"""Embed the source revision and exact build-input digest before bundle signing."""
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
from build_documentation import atomic_write_text


def update_input_digest(digest, root, path):
    relative = path.relative_to(root).as_posix()
    if path.is_symlink():
        # Bind framework aliases as mappings, without following them or
        # hashing the same large binary again through each alias.
        label = ('@symlink/' + relative).encode()
        body = os.fsencode(os.readlink(path))
        digest.update(len(label).to_bytes(8, 'big') + label + len(body).to_bytes(8, 'big') + body)
        return
    label = relative.encode()
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    with os.fdopen(descriptor, 'rb') as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise RuntimeError('Source identity input is not a regular file: ' + relative)
        # Preserve the existing label-length/body-length/body encoding exactly.
        # Stream framework bytes instead of allocating the complete binary.
        digest.update(len(label).to_bytes(8, 'big') + label + before.st_size.to_bytes(8, 'big'))
        count = 0
        while count <= before.st_size:
            chunk = source.read(min(64 * 1024, before.st_size + 1 - count))
            if not chunk:
                break
            count += len(chunk)
            digest.update(chunk)
        after = os.fstat(source.fileno())
    named = os.stat(path, follow_symlinks=False)
    signature = lambda item: (item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns, item.st_ctime_ns)
    if count != before.st_size or signature(before) != signature(after) or signature(after) != signature(named):
        raise RuntimeError('Source identity input changed while being read: ' + relative)


def identity(root):
    resources = {path for path in root.glob('LLMini/Resources/**/*')
                 if path.is_file() and '__pycache__' not in path.parts and not path.name.startswith('.')}
    assets_and_vendor = {path for directory in ('LLMini/Assets.xcassets', 'Vendor/llama.framework')
                        for path in (root / directory).rglob('*')
                        if path.is_file() or path.is_symlink()}
    native_sdk = {path for directory in ('Packages/mlx-swift', 'Packages/SwiftTerm', 'Packages/OpenComputerUse')
                  for path in (root / directory).rglob('*')
                  if (path.is_file() or path.is_symlink()) and
                  not any(part in {'.git', '.build', '.swiftpm', '__pycache__'}
                          for part in path.relative_to(root / directory).parts)}
    paths = sorted(set(root.glob('LLMini/**/*.swift')) | set(root.glob('LLMini/**/*.xcstrings')) |
                   set(root.glob('LLMiniGitSandboxHelper/**/*.swift')) |
                   set(root.glob('LLMiniUpdateHelper/**/*.*')) |
                   set(root.glob('LLMini/**/*.entitlements')) |
                   set(root.glob('LLMiniGitSandboxHelper/**/*.entitlements')) |
                   set(root.glob('LLMini/**/*.plist')) |
                   set(root.glob('LLMiniGitSandboxHelper/**/*.plist')) |
                   set(root.glob('LLMini.xcodeproj/**/Package.resolved')) |
                   set(root.glob('Packages/**/*.swift')) |
                   set(root.glob('Packages/**/*.metal')) |
                   resources |
                   assets_and_vendor |
                   native_sdk |
                   {root / 'Packages/LocalMLXLM/LICENSE', root / 'Packages/LocalMLXLM/LLMINI_PROVENANCE.json'} |
                   {root / 'THIRD_PARTY_NOTICES.md'} |
                   {root / 'LLMini.xcodeproj/project.pbxproj'} |
                   {root / 'project.yml', root / 'scripts/embed-source-identity.py'})
    digest = hashlib.sha256()
    for path in paths:
        update_input_digest(digest, root, path)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    return dict(sourceRevision=revision, sourceFingerprint=digest.hexdigest())


if __name__ == '__main__':
    root = Path(os.environ['SRCROOT']).resolve()
    target = Path(os.environ['TARGET_BUILD_DIR']) / os.environ['UNLOCALIZED_RESOURCES_FOLDER_PATH'] / 'source-identity.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    original = target.read_bytes() if target.exists() else None
    atomic_write_text(target, json.dumps(identity(root), sort_keys=True) + '\n', expected_original=original)
