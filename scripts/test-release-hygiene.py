#!/usr/bin/env python3
"""Exercise the Release artifact audit with synthetic, never-launched bundles."""

import importlib.util
import json
from pathlib import Path
import plistlib
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("release_hygiene", ROOT / "scripts/check-release-hygiene.py")
HYGIENE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HYGIENE)
VERSIONS = {"CFBundleShortVersionString": "1.0", "CFBundleVersion": "1"}


class ReleaseHostPathTests(unittest.TestCase):
    def setUp(self):
        fixtures = ROOT / ".local/fixtures"
        fixtures.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="release-host-paths-", dir=fixtures)
        self.addCleanup(self.temporary.cleanup)
        self.app = Path(self.temporary.name) / "Fixture.app"
        for relative in HYGIENE.BINARIES:
            path = self.app / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"synthetic binary\0")
        (self.app / "Contents/Info.plist").write_bytes(plistlib.dumps(VERSIONS))

    def audit(self, **options):
        def codesign(arguments, **kwargs):
            if "-dvv" in arguments:
                return subprocess.CompletedProcess(arguments, 0, b"flags=0x10000(runtime)\n", b"")
            entitlements = {HYGIENE.AUDIO: True} if arguments[-1] == str(self.app / HYGIENE.BINARIES[0]) else {}
            return subprocess.CompletedProcess(arguments, 0, plistlib.dumps(entitlements), b"")

        with patch.object(HYGIENE, "command", return_value=""), \
             patch.object(HYGIENE.subprocess, "run", side_effect=codesign), \
             patch.object(HYGIENE, "embedded_info", return_value=VERSIONS):
            return HYGIENE.audit(self.app, **options)

    def testAuditRejectsHostPathsInEveryPayload(self):
        for name in [*HYGIENE.BINARIES, "Contents/Resources/default.metallib",
                     "Contents/Resources/Nested.bundle/metadata", "Contents/Resources/config.plist"]:
            with self.subTest(payload=name):
                path = self.app / name
                path.parent.mkdir(parents=True, exist_ok=True)
                original = path.read_bytes() if path.exists() else None
                path.write_bytes(b"\0/Volumes/Build disk/source/fixture.cpp\0")
                try:
                    result = self.audit()
                    self.assertTrue(any("host path" in error and name in error for error in result["errors"]), result)
                finally:
                    if original is None:
                        path.unlink()
                    else:
                        path.write_bytes(original)

    def testRelativeAndSystemSDKPathsRemainAllowed(self):
        resource = self.app / "Contents/Resources/paths"
        resource.parent.mkdir(parents=True)
        resource.write_text("\n".join([
            "Project/Packages/mlx-swift/Source/Cmlx/vector.cpp",
            "Build/DerivedSources/accessor.swift", "Dependencies/checkouts/library/source.swift",
            "/System/Library/Frameworks/AppKit.framework", "/System/Volumes/Data",
            "/Users/Shared", "/usr/lib/libc++.1.dylib",
            "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk",
            "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk",
        ]))
        self.assertEqual(self.audit()["errors"], [])

    def testUserHomesAndFirmlinkHomesAreRejected(self):
        resource = self.app / "Contents/Resources/paths"
        resource.parent.mkdir(parents=True)
        for path in ["/Users/builder/Project", "/System/Volumes/Data/Users/builder/Project",
                     "/System/Volumes/Data/Volumes/Build disk/Project"]:
            with self.subTest(path=path):
                resource.write_text(path)
                self.assertTrue(any("host path" in error for error in self.audit()["errors"]))

    def testExplicitRootsOutsideHomesAndVolumesAreRejected(self):
        resource = self.app / "Contents/Resources/paths"
        resource.parent.mkdir(parents=True)
        for path, option in [("/opt/ci/source", "source_roots"),
                             ("/opt/ci/derived", "derived_data_roots"),
                             ("/opt/ci/checkouts", "package_roots")]:
            with self.subTest(root=path):
                resource.write_text(path + "/file.swift")
                self.assertTrue(any("host path" in error for error in self.audit(**{option: [Path(path)]})["errors"]))

    def testUTF16AndEncodedPropertyListsAreInspected(self):
        resource = self.app / "Contents/Resources/metadata.plist"
        resource.parent.mkdir(parents=True)
        path = "/Users/builder/Project/файл.swift"
        payloads = [path.encode("utf-16-le"), path.encode("utf-16-be"),
                    plistlib.dumps({"source": path}, fmt=plistlib.FMT_BINARY),
                    plistlib.dumps({"source": path}, fmt=plistlib.FMT_XML),
                    json.dumps({"source": path}).replace("/", "\\u002f").encode()]
        for payload in payloads:
            with self.subTest(payload=payload[:20]):
                resource.write_bytes(payload)
                self.assertTrue(any("host path" in error for error in self.audit()["errors"]))

    def testCompressedWheelResourcesAreInspected(self):
        resource = self.app / "Contents/Resources/runtime.whl"
        resource.parent.mkdir(parents=True)
        with zipfile.ZipFile(resource, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("runtime/metadata.txt", "/Users/builder/private/source")
        self.assertTrue(any("host path" in error and "metadata.txt" in error for error in self.audit()["errors"]))

    def testChunkBoundaryCannotHideAPath(self):
        resource = self.app / "Contents/Resources/boundary.metallib"
        resource.parent.mkdir(parents=True)
        resource.write_bytes(b"x" * (64 * 1024 - 5) + b"\0/Users/builder/source\0")
        self.assertTrue(any("host path" in error for error in self.audit()["errors"]))

    def testAllowedLocationsStayAllowedAtChunkBoundariesAndInUTF16(self):
        resource = self.app / "Contents/Resources/paths"
        resource.parent.mkdir(parents=True)
        for encoding in ["utf-8", "utf-16-le", "utf-16-be"]:
            for path in ["/Users/Shared", "/System/Volumes/Data"]:
                with self.subTest(encoding=encoding, path=path):
                    resource.write_bytes(b"x" * (64 * 1024 - 5) + b"\0" + path.encode(encoding) + b"\0\0")
                    self.assertEqual(self.audit()["errors"], [])

    def testFrameworkAliasesDoNotDuplicateOrEscapeTheAudit(self):
        alias = self.app / "Contents/Frameworks/llama.framework/llama"
        alias.symlink_to("Versions/A/llama")
        self.assertEqual(self.audit()["errors"], [])
        alias.unlink()
        alias.symlink_to(Path(self.temporary.name) / "outside")
        self.assertTrue(any("symlink" in error for error in self.audit()["errors"]))


if __name__ == "__main__":
    unittest.main()
